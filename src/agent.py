"""Support agent loop on the OpenAI Responses API.

One BooklyAgent is one support session. The session owns the trusted identity (customer_id,
or None for a guest); the model only picks tools and business arguments.
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from datetime import date, datetime, timezone
from typing import Any

from src import tools as bookly_tools
from src.config import resolve_model, resolve_reasoning_effort
from src.prompts import PROMPT_CACHE_KEY, build_dynamic_context, build_instructions
from src.store import BooklyStore
from src.tool_schemas import tool_schemas, validate_arguments
from src.trace import (
    TokenUsage,
    ToolCallTrace,
    TurnTrace,
    estimate_cost_usd,
    evaluate_guardrail,
)

logger = logging.getLogger("bookly.agent")

MAX_TOOL_ROUNDS = 6
MAX_USER_MESSAGE_CHARS = 4000

FALLBACK_REPLY = (
    "I'm sorry, I wasn't able to finish that request just now. Could you rephrase it or share a bit more "
    "detail? I can also connect you with a human support agent if you prefer."
)


def _get(item: Any, name: str, default: Any = None) -> Any:
    """Read a field from an SDK object or a plain dict."""
    if isinstance(item, dict):
        return item.get(name, default)
    return getattr(item, name, default)


class BooklyAgent:
    def __init__(
        self,
        store: BooklyStore,
        customer_id: str | None = None,
        *,
        client: Any | None = None,
        model: str | None = None,
        reasoning_effort: str | None = None,
        today: date | None = None,
        max_tool_rounds: int = MAX_TOOL_ROUNDS,
        session_id: str | None = None,
    ):
        self.store = store
        self.customer_id: str | None = None
        if customer_id is not None:
            customer = store.get_customer(customer_id)
            if customer is None:
                raise ValueError(f"Unknown customer {customer_id!r}.")
            self.customer_id = customer.customer_id
        self._client = client
        self.model = resolve_model(model)
        self.reasoning_effort = resolve_reasoning_effort(reasoning_effort)
        self.today = today or date.today()
        if max_tool_rounds < 1:
            raise ValueError("max_tool_rounds must be at least 1.")
        self.max_tool_rounds = max_tool_rounds
        self.session_id = session_id or uuid.uuid4().hex[:12]
        self.traces: list[TurnTrace] = []
        self.history: list[Any] = []
        self._start_conversation()

    @property
    def authenticated(self) -> bool:
        return self.customer_id is not None

    @property
    def mode(self) -> str:
        return "authenticated" if self.authenticated else "guest"

    @property
    def tool_definitions(self) -> list[dict[str, Any]]:
        return tool_schemas(self.authenticated)

    def _start_conversation(self) -> None:
        customer = self.store.get_customer(self.customer_id) if self.customer_id else None
        context = build_dynamic_context(self.today, customer)
        self.history = [{"role": "developer", "content": context}]

    def reset_conversation(self, *, reset_store: bool = False, clear_traces: bool = False) -> None:
        if reset_store:
            self.store.reset()
            if self.customer_id and self.store.get_customer(self.customer_id) is None:
                raise ValueError("The signed-in customer no longer exists after the store reset.")
        if clear_traces:
            self.traces.clear()
        self._start_conversation()

    @property
    def client(self) -> Any:
        if self._client is None:
            from openai import OpenAI  # lazy, so constructing an agent needs no API key

            self._client = OpenAI()
        return self._client

    @staticmethod
    def _tool_error(code: str, message: str) -> dict[str, Any]:
        return {"ok": False, "error_code": code, "error": message}

    def _run_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        """customer_id and today always come from the session, never from the model."""
        store, cid, today = self.store, self.customer_id, self.today
        if name == "lookup_customer_orders":
            return bookly_tools.lookup_customer_orders(store, cid)
        if name == "get_order_details":
            return bookly_tools.get_order_details(store, cid, args["order_id"])
        if name == "check_return_eligibility":
            return bookly_tools.check_return_eligibility(
                store, cid, args["order_id"], item_ids=args["item_ids"], today=today
            )
        if name == "create_return_refund":
            return bookly_tools.create_return_refund(
                store,
                cid,
                args["order_id"],
                args["reason"],
                customer_confirmed=args["customer_confirmed"],
                item_ids=args["item_ids"],
                today=today,
            )
        if name == "lookup_guest_order":
            return bookly_tools.lookup_guest_order(store, args["order_id"], args["email"])
        if name == "escalate_to_human":
            return bookly_tools.escalate_to_human(
                store, cid, args["summary"], order_id=args.get("order_id"), priority=args["priority"]
            )
        return self._tool_error("unknown_tool", f"Unknown tool: {name}.")

    def execute_tool_call(self, call_id: str, name: str, raw_arguments: Any) -> ToolCallTrace:
        """Validate and run one tool call from the model. Never raises."""
        started = time.perf_counter()
        schemas = {t["name"]: t for t in self.tool_definitions}
        parsed: dict[str, Any] = {}
        ignored: list[str] = []

        try:
            loaded = json.loads(raw_arguments) if isinstance(raw_arguments, str) and raw_arguments.strip() else {}
        except (json.JSONDecodeError, TypeError):
            loaded = None

        if name not in schemas:
            # Includes tools that exist but are not offered in this mode, such as a guest calling get_order_details.
            code = "tool_not_available" if name in bookly_tools.TOOLS else "unknown_tool"
            result = self._tool_error(code, f"Tool {name} is not available in this session.")
        elif not isinstance(loaded, dict):
            result = self._tool_error("invalid_arguments", "Tool arguments must be a JSON object.")
        else:
            parsed = loaded
            clean, ignored, problem = validate_arguments(schemas[name], loaded)
            if problem:
                result = self._tool_error("invalid_arguments", problem)
            else:
                try:
                    result = self._run_tool(name, clean)
                except Exception:  # a tool bug must not end the conversation
                    logger.exception("Tool %s raised", name)
                    result = self._tool_error("tool_error", "The tool failed unexpectedly.")

        if ignored:
            logger.warning("Ignored undeclared arguments %s for tool %s", ignored, name)
        guardrail, reason = evaluate_guardrail(name, result)
        return ToolCallTrace(
            call_id=call_id,
            tool_name=name,
            arguments=parsed,
            ignored_arguments=ignored,
            result=result,
            ok=result.get("ok") is True,
            guardrail_triggered=guardrail,
            guardrail_reason=reason,
            error_code=result.get("error_code"),
            duration_ms=round((time.perf_counter() - started) * 1000, 3),
        )

    def _usage_from(self, response: Any) -> TokenUsage:
        usage = _get(response, "usage")
        if usage is None:
            return TokenUsage()
        input_details = _get(usage, "input_tokens_details")
        output_details = _get(usage, "output_tokens_details")
        input_tokens = int(_get(usage, "input_tokens", 0) or 0)
        cached = int(_get(input_details, "cached_tokens", 0) or 0)
        writes = int(_get(input_details, "cache_write_tokens", 0) or 0)
        output_tokens = int(_get(usage, "output_tokens", 0) or 0)
        return TokenUsage(
            input_tokens=input_tokens,
            cached_input_tokens=cached,
            cache_write_tokens=writes,
            output_tokens=output_tokens,
            reasoning_tokens=int(_get(output_details, "reasoning_tokens", 0) or 0),
            estimated_cost_usd=estimate_cost_usd(self.model, input_tokens, cached, output_tokens, writes),
        )

    def _create_response(self, tool_choice: str) -> Any:
        return self.client.responses.create(
            model=self.model,
            instructions=build_instructions(),
            input=list(self.history),
            tools=self.tool_definitions,
            tool_choice=tool_choice,
            reasoning={"effort": self.reasoning_effort},
            prompt_cache_key=PROMPT_CACHE_KEY,
        )

    def send(self, user_message: str) -> TurnTrace:
        """Run one customer turn through the tool loop, capped at max_tool_rounds."""
        text = (user_message or "").strip()
        if not text:
            raise ValueError("Message is empty.")
        text = text[:MAX_USER_MESSAGE_CHARS]

        started = time.perf_counter()
        turn_start = len(self.history)
        self.history.append({"role": "user", "content": text})
        usage = TokenUsage()
        calls: list[ToolCallTrace] = []
        reply = ""
        rounds = 0
        hit_limit = False

        try:
            while True:
                rounds += 1
                last_round = rounds >= self.max_tool_rounds
                # The last round forbids tools so the model has to answer in text.
                response = self._create_response("none" if last_round else "auto")
                usage.add(self._usage_from(response))
                output = list(_get(response, "output", []) or [])
                function_calls = [i for i in output if _get(i, "type") == "function_call"]

                if not function_calls:
                    self.history.extend(output)
                    reply = (_get(response, "output_text", "") or "").strip()
                    break

                if last_round:
                    # The model ignored tool_choice=none; skip the call so history has no dangling function_call.
                    hit_limit = True
                    break

                self.history.extend(output)
                for call in function_calls:
                    trace = self.execute_tool_call(
                        _get(call, "call_id"), _get(call, "name"), _get(call, "arguments")
                    )
                    calls.append(trace)
                    self.history.append(
                        {
                            "type": "function_call_output",
                            "call_id": _get(call, "call_id"),
                            "output": json.dumps(trace.result, default=str),
                        }
                    )
        except Exception:
            del self.history[turn_start:]  # drop the partial turn, tool calls included
            raise

        if not reply:
            hit_limit = hit_limit or rounds >= self.max_tool_rounds
            logger.warning(
                "Session %s: no final reply (rounds=%d, round_limit=%s). Using fallback.",
                self.session_id,
                rounds,
                hit_limit,
            )
            reply = FALLBACK_REPLY
            self.history.append({"role": "assistant", "content": reply})

        trace = TurnTrace(
            turn_id=uuid.uuid4().hex[:12],
            timestamp=datetime.now(timezone.utc).isoformat(),
            session_id=self.session_id,
            customer_id=self.customer_id,
            mode=self.mode,
            user_message=text,
            assistant_reply=reply,
            model=self.model,
            reasoning_effort=self.reasoning_effort,
            latency_ms=round((time.perf_counter() - started) * 1000, 3),
            llm_rounds=rounds,
            usage=usage,
            tool_calls=calls,
            escalated=any(c.tool_name == "escalate_to_human" and c.ok for c in calls),
            hit_round_limit=hit_limit,
        )
        self.traces.append(trace)
        return trace
