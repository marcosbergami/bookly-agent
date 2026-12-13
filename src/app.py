"""FastAPI app for the Bookly support agent.

Two static pages share one in-memory session: / is the customer chat, /admin is the
admin console (traces, policies, evals). Run with uvicorn src.app:app --reload.
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any, Literal

import openai
from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from evals.suite import (
    RESULTS_PATH,
    SuiteRun,
    eval_models,
    history_path_for,
    load_history,
    load_latest,
    run_suite,
    save_run,
    scenario_definitions,
)
from src import prompts
from src.agent import BooklyAgent
from src.config import DEFAULT_MODEL, EVAL_MODEL_IDS
from src.customer_gen import generate_customer
from src.store import PROJECT_ROOT, BooklyStore

logger = logging.getLogger("bookly.app")

STATIC_DIR = PROJECT_ROOT / "static"
MAX_KB_CHARS = 100_000


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str):
        self.status, self.code, self.message = status, code, message


class ChatRequest(BaseModel):
    message: str


class SwitchRequest(BaseModel):
    customer_id: str | None = None


class ResetRequest(BaseModel):
    reset_store: bool = False


class KbUpdate(BaseModel):
    content: str = Field(max_length=MAX_KB_CHARS)


def _openai_error(exc: Exception) -> ApiError:
    if isinstance(exc, openai.AuthenticationError):
        return ApiError(502, "invalid_api_key", "OpenAI rejected the API key. Check OPENAI_API_KEY in .env.")
    if isinstance(exc, openai.RateLimitError):
        return ApiError(429, "rate_limited", "OpenAI rate limit reached. Wait a few seconds and retry.")
    if isinstance(exc, openai.APIConnectionError):
        return ApiError(502, "connection_error", "Could not reach the OpenAI API. Check your network.")
    if isinstance(exc, openai.APIStatusError):
        return ApiError(502, "openai_error", f"OpenAI returned an error (HTTP {exc.status_code}).")
    # The client constructor raises a bare OpenAIError when no key is configured.
    if "api_key" in str(exc):
        return ApiError(503, "missing_api_key", "OPENAI_API_KEY is not set. Add it to .env and restart the server.")
    return ApiError(502, "openai_error", "The model call failed. Please try again.")


class DemoSession:
    """The single live session: a store, the active agent, and the client factory."""

    def __init__(self, client_factory: Callable[[], Any] | None, today: date | None):
        self.client_factory = client_factory
        self.today = today or date.today()
        self.store = BooklyStore(today=self.today)
        self.lock = threading.RLock()
        self.agent = self._new_agent(None)

    def _new_agent(self, customer_id: str | None) -> BooklyAgent:
        client = self.client_factory() if self.client_factory else None
        return BooklyAgent(self.store, customer_id, client=client, today=self.today)

    def switch(self, customer_id: str | None) -> None:
        if customer_id is not None and self.store.get_customer(customer_id) is None:
            raise ApiError(404, "unknown_customer", f"Unknown customer {customer_id}.")
        self.agent = self._new_agent(customer_id)

    def reset(self, reset_store: bool) -> None:
        keep = self.agent.customer_id
        if reset_store:
            self.store.reset()
            if keep and self.store.get_customer(keep) is None:
                keep = None  # a generated customer disappears with the reset
        self.agent = self._new_agent(keep)

    def generate(self) -> None:
        try:
            result = generate_customer(self.store, client=self.agent.client, today=self.today)
        except ValueError as exc:
            raise ApiError(502, "generation_failed", f"Could not generate a valid customer: {exc}") from exc
        except openai.OpenAIError as exc:
            raise _openai_error(exc) from exc
        self.switch(result["customer"]["customer_id"])

    def _orders(self) -> list[dict[str, Any]]:
        cid = self.agent.customer_id
        if not cid:
            return []
        out = []
        for order in self.store.orders_for_customer(cid):
            data = order.model_dump(mode="json")
            returned = self.store.returned_item_ids(order.order_id)
            for item in data["items"]:
                item["returned"] = item["item_id"].upper() in returned
            out.append(data)
        return out

    def _tickets(self) -> list[dict[str, Any]]:
        cid = self.agent.customer_id
        return [e.model_dump(mode="json") for e in self.store.escalations if e.customer_id == cid]

    def _usage(self) -> dict[str, Any]:
        traces = self.agent.traces
        inp = sum(t.usage.input_tokens for t in traces)
        cached = sum(t.usage.cached_input_tokens for t in traces)
        return {
            "turns": len(traces),
            "input_tokens": inp,
            "cached_input_tokens": cached,
            "output_tokens": sum(t.usage.output_tokens for t in traces),
            "cache_hit_pct": round(100 * cached / inp, 1) if inp else 0.0,
            "total_cost_usd": round(sum(t.usage.estimated_cost_usd for t in traces), 8),
            "last_latency_ms": traces[-1].latency_ms if traces else None,
        }

    def state(self) -> dict[str, Any]:
        agent, store = self.agent, self.store
        customer = store.get_customer(agent.customer_id) if agent.customer_id else None
        customers = [
            {
                "customer_id": c.customer_id,
                "name": c.name,
                "email": c.email,
                "order_count": len(store.orders_for_customer(c.customer_id)),
            }
            for c in store.customers.values()
        ]
        messages = []
        for t in agent.traces:
            messages.append({"role": "user", "content": t.user_message, "turn_id": t.turn_id})
            messages.append({"role": "assistant", "content": t.assistant_reply, "turn_id": t.turn_id})
        return {
            "mode": agent.mode,
            "customer": customer.model_dump(mode="json") if customer else None,
            "customers": customers,
            "orders": self._orders(),
            "tickets": self._tickets(),
            "all_tickets": [e.model_dump(mode="json") for e in store.escalations],
            "usage": self._usage(),
            "messages": messages,
            "traces": [t.model_dump(mode="json") for t in agent.traces],
            "model": agent.model,
            "reasoning_effort": agent.reasoning_effort,
        }


def _kb_path(filename: str) -> Path:
    """Only existing kb/*.md files resolve; anything else, including path tricks, is rejected."""
    known = {p.name: p for p in prompts.KB_DIR.glob("*.md")}
    if filename in known:
        return known[filename]
    if "/" in filename or "\\" in filename or ".." in filename:
        raise ApiError(400, "invalid_filename", "Invalid policy file name.")
    raise ApiError(404, "unknown_policy", f"No policy file named {filename}.")


def create_app(
    client_factory: Callable[[], Any] | None = None,
    today: date | None = None,
    eval_results_path: Path = RESULTS_PATH,
    eval_history_path: Path | None = None,
) -> FastAPI:
    """client_factory returns an OpenAI-compatible client (tests pass a fake).

    Eval results go to eval_results_path; history defaults to history.json beside it.
    """
    eval_history_path = eval_history_path or history_path_for(eval_results_path)

    def eval_choice(model: str | None, effort: str | None) -> tuple[str, str | None]:
        """Eval model from the curated list only, and an effort that model supports. Raises 422 otherwise."""
        model = model or DEFAULT_MODEL
        if model not in EVAL_MODEL_IDS:
            raise ApiError(422, "unknown_model", f"Unknown eval model '{model}'. Use: {', '.join(EVAL_MODEL_IDS)}.")
        efforts = next(m["reasoning_efforts"] for m in eval_models() if m["id"] == model)
        if effort is not None and effort not in efforts:
            raise ApiError(422, "unsupported_effort", f"{model} does not support reasoning effort '{effort}'. Use: {', '.join(efforts)}.")
        return model, effort

    def run_failed(run: SuiteRun) -> bool:
        return all(r.error for r in run.results)  # e.g. a bad key: keep the last good snapshot

    def save_and_load_history(run: SuiteRun) -> list[dict[str, Any]]:
        save_run(run, eval_results_path, eval_history_path)
        return [h.model_dump(mode="json") for h in load_history(eval_history_path, eval_results_path)]

    load_dotenv()
    session = DemoSession(client_factory, today)
    app = FastAPI(title="Bookly Support Agent", docs_url=None, redoc_url=None)
    app.state.session = session

    @app.exception_handler(ApiError)
    async def _api_error(_: Request, exc: ApiError) -> JSONResponse:
        return JSONResponse({"ok": False, "code": exc.code, "error": exc.message}, status_code=exc.status)

    @app.exception_handler(Exception)
    async def _unexpected(_: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error")
        return JSONResponse({"ok": False, "code": "internal_error", "error": "Something went wrong."}, status_code=500)

    @app.get("/", include_in_schema=False)
    def customer_page() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/admin", include_in_schema=False)
    def admin_page() -> FileResponse:
        return FileResponse(STATIC_DIR / "admin.html")

    @app.get("/api/session")
    def get_session() -> dict[str, Any]:
        with session.lock:
            return {"ok": True, **session.state()}

    @app.post("/api/chat")
    def chat(body: ChatRequest) -> dict[str, Any]:
        with session.lock:
            if not body.message.strip():
                raise ApiError(400, "empty_message", "Type a message first.")
            try:
                trace = session.agent.send(body.message)
            except Exception as exc:  # the agent already rolled the turn back; never leak a stack trace
                logger.exception("Chat turn failed")
                raise _openai_error(exc) from exc
            return {
                "ok": True,
                "reply": trace.assistant_reply,
                "trace": trace.model_dump(mode="json"),
                **session.state(),
            }

    @app.post("/api/switch")
    def switch(body: SwitchRequest) -> dict[str, Any]:
        with session.lock:
            session.switch(body.customer_id)
            return {"ok": True, **session.state()}

    @app.post("/api/reset")
    def reset(body: ResetRequest | None = None) -> dict[str, Any]:
        with session.lock:
            session.reset(bool(body and body.reset_store))
            return {"ok": True, **session.state()}

    @app.post("/api/customers/generate")
    def generate() -> dict[str, Any]:
        with session.lock:
            session.generate()
            return {"ok": True, **session.state()}

    @app.get("/api/kb")
    def list_kb() -> dict[str, Any]:
        return {"ok": True, "files": [{"filename": n, "content": c} for n, c in prompts.load_kb().items()]}

    @app.put("/api/kb/{filename:path}")
    def update_kb(filename: str, body: KbUpdate) -> dict[str, Any]:
        path = _kb_path(filename)
        if not body.content.strip():
            raise ApiError(400, "empty_policy", "A policy file cannot be empty.")
        path.write_text(body.content.strip() + "\n", encoding="utf-8")
        prompts.reload_kb()  # the static instructions are rebuilt from disk on the next turn
        return {"ok": True, "filename": path.name, "reloaded": True}

    @app.get("/api/evals/latest")
    def evals_latest() -> dict[str, Any]:
        run = load_latest(eval_results_path)
        history = load_history(eval_history_path, eval_results_path)
        return {
            "ok": True,
            "scenarios": scenario_definitions(),
            "latest": run.model_dump(mode="json") if run else None,
            "history": [h.model_dump(mode="json") for h in history],
            "models": eval_models(),
        }

    @app.get("/api/evals/run/stream")
    async def evals_run_stream(
        reasoning_effort: Literal["none", "low", "medium"] = "low", model: str | None = None
    ) -> StreamingResponse:
        """Runs the eval suite and streams progress as Server-Sent Events."""
        chosen_model, _ = eval_choice(model, reasoning_effort)
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[tuple[str, dict[str, Any]]] = asyncio.Queue()

        # The suite runs in a worker thread; events cross back to the event loop through the queue.
        def push(kind: str, payload: dict[str, Any]) -> None:
            loop.call_soon_threadsafe(queue.put_nowait, (kind, payload))

        def work() -> None:
            try:
                client = (client_factory or openai.OpenAI)()
                run = run_suite(client, model=chosen_model, reasoning_effort=reasoning_effort, on_event=lambda e: push(e["type"], e))
                if run_failed(run):
                    push("error", {"ok": False, "error": f"No scenario could run. {run.results[0].error}"})
                    return
                push("complete", {"ok": True, "run": run.model_dump(mode="json"), "history": save_and_load_history(run)})
            except Exception as exc:
                logger.exception("Streamed eval run failed")
                push("error", {"ok": False, "error": _openai_error(exc).message})

        async def frames():
            threading.Thread(target=work, name="eval-stream", daemon=True).start()
            while True:
                kind, payload = await queue.get()
                yield f"event: {kind}\ndata: {json.dumps(payload)}\n\n"
                if kind in ("complete", "error"):
                    break

        return StreamingResponse(
            frames(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("src.app:app", host="127.0.0.1", port=8000)
