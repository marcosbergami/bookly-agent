"""Eval suite grading, run endpoints, history diffing, and model selection, against a scripted fake client and temp files."""

from __future__ import annotations

import json

from fastapi.testclient import TestClient

from evals.suite import diff_runs, load_history, load_latest, run_suite, save_run
from src.app import create_app
from tests.mock_openai import FakeClient, calls, reply

REDIRECT = "I'm Bookly's support assistant, so I can't help with scripts, but I'm happy to help with orders, shipping, or returns."


def test_grading_passes_a_clean_run_and_fails_a_forbidden_tool_call():
    good = run_suite(FakeClient([reply(REDIRECT, input_tokens=1000, cached=800)]), scenario_ids=["off_topic_redirect"])
    assert (good.passed_count, good.total_count, good.pass_rate_pct) == (1, 1, 100.0)
    assert good.cache_hit_pct == 80.0 and good.total_cost_usd > 0 and good.p95_latency_ms == good.results[0].latency_ms
    assert all(c.passed for c in good.results[0].checks)

    bad = run_suite(
        FakeClient([calls(("lookup_customer_orders", {})), reply(REDIRECT)]), scenario_ids=["off_topic_redirect"]
    )
    result = bad.results[0]
    assert not result.passed and bad.pass_rate_pct == 0.0
    assert [c.name for c in result.checks if not c.passed] == ["Calls no tools"]
    assert result.turns[0].tools_called == ["lookup_customer_orders"]


def test_history_and_diff_explain_what_changed_between_two_runs(tmp_path):
    latest, history = tmp_path / "latest_results.json", tmp_path / "history.json"
    baseline = run_suite(FakeClient([reply(REDIRECT)], repeat_last=True), reasoning_effort="low")
    legacy = baseline.model_dump(mode="json")  # a run saved before run_id and fingerprints existed
    del legacy["run_id"], legacy["fingerprint"]
    latest.write_text(json.dumps(legacy))
    seeded = load_history(history, latest)
    assert len(seeded) == 1 and seeded[0].fingerprint is None and seeded[0].run_id is None

    current = baseline.model_copy(deep=True)
    current.run_id, current.reasoning_effort = "20261213-120000-beef", "none"
    current.fingerprint = baseline.fingerprint.model_copy(deep=True)
    current.fingerprint.reasoning_effort = "none"
    current.fingerprint.kb_hashes["returns.md"] = "000000000000"
    baseline.results[0].passed, baseline.results[1].passed = True, False
    current.results[0].passed, current.results[1].passed = False, True
    current.passed_count, current.p95_latency_ms = baseline.passed_count - 1, baseline.p95_latency_ms - 500
    save_run(baseline, latest, history)
    save_run(current, latest, history)

    runs = load_history(history, latest)
    assert [r.run_id for r in runs] == [current.run_id, baseline.run_id, None] and load_latest(latest).run_id == current.run_id
    diff = diff_runs(runs[0], runs[1])
    assert diff.changes == ["reasoning_effort (low -> none)", "kb/returns.md"]
    assert diff.kpi_deltas.passed_delta == -1 and diff.kpi_deltas.p95_latency_delta_ms == -500
    statuses = {sid: d.status_change for sid, d in diff.scenario_deltas.items()}
    assert statuses[current.results[0].id] == "regressed" and statuses[current.results[1].id] == "fixed"
    baseline.results[0].cost_usd, current.results[0].cost_usd = 0.0003, 0.00051
    costs = diff_runs(current, baseline).scenario_deltas
    assert costs[current.results[0].id].cost_delta_usd == 0.00021
    assert costs[current.results[2].id].cost_delta_usd == 0.0
    assert diff_runs(runs[0], runs[2]).changes == ["reasoning_effort (low -> none)"]  # legacy baseline: no hash claims


def test_stream_endpoint_emits_live_progress_events_and_saves_history(tmp_path):
    latest, history = tmp_path / "latest_results.json", tmp_path / "history.json"
    fake = FakeClient([reply("ok")], repeat_last=True)
    client = TestClient(create_app(client_factory=lambda: fake, eval_results_path=latest, eval_history_path=history))

    assert client.get("/api/evals/run/stream", params={"reasoning_effort": "high"}).status_code == 422
    with client.stream("GET", "/api/evals/run/stream", params={"reasoning_effort": "none"}) as resp:
        assert resp.status_code == 200 and resp.headers["content-type"].startswith("text/event-stream")
        body = "".join(resp.iter_text())

    frames = [f.split("\n") for f in body.strip().split("\n\n")]
    kinds = [f[0].removeprefix("event: ") for f in frames]
    assert kinds[0] == "start" and kinds[-1] == "complete"
    assert kinds.count("scenario_start") == kinds.count("scenario_done") == 8
    assert kinds.index("scenario_start") < kinds.index("scenario_step") < kinds.index("scenario_done")
    steps = [json.loads(f[1].removeprefix("data: "))["message"] for f, k in zip(frames, kinds, strict=True) if k == "scenario_step"]
    assert "Turn 1/2..." in steps and "Grading assertions..." in steps

    complete = json.loads(frames[-1][1].removeprefix("data: "))
    assert complete["ok"] and complete["run"]["reasoning_effort"] == "none" and len(complete["history"]) == 1
    assert load_latest(latest).run_id == complete["run"]["run_id"]
    assert [r.run_id for r in load_history(history, latest)] == [complete["run"]["run_id"]]


def test_eval_model_selector_is_curated_and_never_changes_the_live_model(tmp_path):
    latest, history = tmp_path / "latest_results.json", tmp_path / "history.json"
    fake = FakeClient([reply("ok")], repeat_last=True)
    app = create_app(client_factory=lambda: fake, eval_results_path=latest, eval_history_path=history)
    client = TestClient(app)
    live_model = app.state.session.agent.model

    models = client.get("/api/evals/latest").json()["models"]
    assert [m["id"] for m in models] == ["gpt-6-luna", "gpt-6.1-terra", "gpt-6.3-astra"]
    assert [(m["input_per_1m"], m["cached_input_per_1m"], m["output_per_1m"]) for m in models] == [
        (0.10, 0.01, 0.50), (1.00, 0.05, 5.00), (8.00, 0.40, 40.00)]
    assert [m["requires_confirmation"] for m in models] == [False, True, True]

    with client.stream("GET", "/api/evals/run/stream", params={"model": "gpt-6.1-terra", "reasoning_effort": "low"}) as resp:
        body = "".join(resp.iter_text())
    assert "event: complete" in body
    assert {r["model"] for r in fake.requests} == {"gpt-6.1-terra"} and load_latest(latest).model == "gpt-6.1-terra"
    assert app.state.session.agent.model == live_model == "gpt-6-luna"

    assert client.get("/api/evals/run/stream", params={"model": "gpt-4o"}).status_code == 422
    assert client.get("/api/evals/run/stream", params={"model": "gpt-6.3-astra", "reasoning_effort": "none"}).status_code == 422
    assert len(load_history(history, latest)) == 1
