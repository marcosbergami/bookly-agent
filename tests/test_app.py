"""Web API tests with a scripted fake client. KB tests run against a temporary copy of kb/."""

from __future__ import annotations

import shutil
from datetime import date

import pytest
from fastapi.testclient import TestClient

from src import prompts
from src.app import create_app
from tests.mock_openai import FakeClient, calls, reply

TODAY = date(2026, 12, 11)
SARAH, DAVID, MAYA = "CUST-1001", "CUST-1002", "CUST-1003"


@pytest.fixture
def kb_dir(tmp_path, monkeypatch):
    """Point the policy loader at a temp copy of kb/ and restore the real cache afterwards."""
    copy = tmp_path / "kb"
    shutil.copytree(prompts.KB_DIR, copy)
    monkeypatch.setattr(prompts, "KB_DIR", copy)
    prompts.reload_kb()
    yield copy
    monkeypatch.undo()
    prompts.reload_kb()


@pytest.fixture
def make_client(kb_dir):
    def build(script=()):
        fake = FakeClient(list(script), repeat_last=True) if script else FakeClient([reply("ok")], repeat_last=True)
        return TestClient(create_app(client_factory=lambda: fake, today=TODAY)), fake

    return build


def test_chat_runs_tools_and_returns_trace_and_totals(make_client):
    script = [
        calls(("check_return_eligibility", {"order_id": "ORD-3002", "item_ids": ["ITEM-106"]}), cached=0),
        reply("The signed edition is final sale.", input_tokens=1200, cached=1000),
    ]
    client, fake = make_client(script)
    client.post("/api/switch", json={"customer_id": MAYA})
    fake.responses.repeat_last = False
    data = client.post("/api/chat", json={"message": "Return my signed copy from ORD-3002"}).json()

    assert data["ok"] and data["reply"] == "The signed edition is final sale."
    trace = data["trace"]
    assert [c["tool_name"] for c in trace["tool_calls"]] == ["check_return_eligibility"]
    assert trace["tool_calls"][0]["guardrail_triggered"] is True and trace["customer_id"] == MAYA
    assert trace["llm_rounds"] == 2 and trace["usage"]["estimated_cost_usd"] > 0
    assert data["usage"]["turns"] == 1 and data["usage"]["input_tokens"] == 2200
    assert data["usage"]["cache_hit_pct"] == round(100 * 1000 / 2200, 1)
    assert [m["role"] for m in data["messages"]] == ["user", "assistant"]
    signed = next(i for o in data["orders"] for i in o["items"] if i["item_id"] == "ITEM-106")
    assert signed["is_final_sale"] and not signed["returned"]


def test_openai_failure_returns_clean_json_error_and_keeps_history_valid(make_client):
    client, _ = make_client([RuntimeError("boom")])
    res = client.post("/api/chat", json={"message": "hi"})
    assert res.status_code == 502 and res.json()["ok"] is False and "boom" not in res.text
    assert client.post("/api/chat", json={"message": "   "}).status_code == 400
    assert client.get("/api/session").json()["traces"] == []


def test_switch_isolates_customer_context_including_guest(make_client):
    client, _ = make_client()
    client.post("/api/switch", json={"customer_id": SARAH})
    client.post("/api/chat", json={"message": "hello"})
    david = client.post("/api/switch", json={"customer_id": DAVID}).json()
    assert david["customer"]["customer_id"] == DAVID and david["messages"] == [] and david["usage"]["turns"] == 0
    assert {o["order_id"] for o in david["orders"]} == {"ORD-2001"}
    guest = client.post("/api/switch", json={"customer_id": None}).json()
    assert guest["mode"] == "guest" and guest["customer"] is None and guest["orders"] == []
    assert client.post("/api/switch", json={"customer_id": "CUST-9999"}).status_code == 404


def test_reset_with_reset_store_restores_mutated_orders(make_client):
    script = [
        calls(("create_return_refund", {"order_id": "ORD-2001", "item_ids": None, "reason": "changed mind", "customer_confirmed": True})),
        reply("Refunded."),
    ]
    client, fake = make_client(script)
    client.post("/api/switch", json={"customer_id": DAVID})
    fake.responses.repeat_last = False
    after = client.post("/api/chat", json={"message": "Yes, please refund ORD-2001"}).json()
    order = after["orders"][0]
    assert order["status"] == "returned" and order["items"][0]["returned"] is True

    kept = client.post("/api/reset", json={"reset_store": False}).json()
    assert kept["orders"][0]["status"] == "returned" and kept["messages"] == []
    restored = client.post("/api/reset", json={"reset_store": True}).json()
    assert restored["orders"][0]["status"] == "delivered" and restored["orders"][0]["items"][0]["returned"] is False
    assert restored["customer"]["customer_id"] == DAVID


def test_kb_update_rejects_path_traversal_and_reloads_valid_edit(make_client, kb_dir):
    client, _ = make_client()
    files = {f["filename"] for f in client.get("/api/kb").json()["files"]}
    assert files == {"account.md", "returns.md", "shipping.md"}

    secret = kb_dir.parent / "secret.md"
    secret.write_text("keep")
    for bad in ("..%2Fsecret.md", "..%2F..%2Fetc%2Fpasswd", "notes.md"):
        res = client.put(f"/api/kb/{bad}", json={"content": "pwned"})
        assert res.status_code in (400, 404) and res.json()["ok"] is False
    assert secret.read_text() == "keep" and not (kb_dir / "notes.md").exists()

    ok = client.put("/api/kb/returns.md", json={"content": "# Returns\nWindow is 45 days."})
    assert ok.json() == {"ok": True, "filename": "returns.md", "reloaded": True}
    assert (kb_dir / "returns.md").read_text().startswith("# Returns")
    assert "Window is 45 days." in prompts.build_instructions()
