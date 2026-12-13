"""Run the live eval suite from the terminal.

    python -m evals.run_evals [--reasoning-effort none|low|medium] [--scenario ID] [--no-save]

Needs OPENAI_API_KEY. Exits 0 if every selected scenario passes, 1 otherwise.
"""

from __future__ import annotations

import argparse
import sys

import openai
from dotenv import load_dotenv

from evals.suite import (
    RESULTS_PATH,
    SCENARIO_IDS,
    Scenario,
    ScenarioResult,
    SuiteRun,
    run_suite,
    save_run,
)


def _render_progress(completed: int, total: int, label: str, *, is_tty: bool) -> None:
    width = 24
    filled = round(width * completed / total) if total else width
    bar = "█" * filled + "░" * (width - filled)
    line = f"[{bar}] {completed}/{total}  {label}"
    if is_tty:
        sys.stderr.write(f"\r\033[2K{line}")
        sys.stderr.flush()
    else:
        print(line, file=sys.stderr, flush=True)


def print_report(run: SuiteRun) -> None:
    print(f"\n{'Scenario':<42} {'Result':<7} {'Checks':>7} {'Latency':>9} {'Cost':>10}")
    print("-" * 79)
    for r in run.results:
        ok = sum(c.passed for c in r.checks)
        cost = f"${r.cost_usd:.5f}"
        print(f"{r.name:<42} {'PASS' if r.passed else 'FAIL':<7} {f'{ok}/{len(r.checks)}':>7} {r.latency_ms:>7.0f}ms {cost:>10}")
    print("-" * 79)
    print(
        f"{run.passed_count}/{run.total_count} passed ({run.pass_rate_pct:.0f}%) | {run.model} | effort {run.reasoning_effort} | "
        f"p95 {run.p95_latency_ms:.0f}ms | cache {run.cache_hit_pct:.0f}% | total ${run.total_cost_usd:.5f}"
    )
    for r in run.results:
        problems = [f"  - {c.name} ({c.detail})" for c in r.checks if not c.passed] + ([f"  - {r.error}"] if r.error else [])
        if problems:
            print(f"\nFailed: {r.id}")
            print("\n".join(problems))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evals.run_evals", description=__doc__.split("\n")[0])
    parser.add_argument("--reasoning-effort", choices=["none", "low", "medium"], help="default: OPENAI_REASONING_EFFORT or low")
    parser.add_argument("--scenario", action="append", choices=SCENARIO_IDS, metavar="ID", help="run only this scenario (repeatable)")
    parser.add_argument("--no-save", action="store_true", help=f"do not write {RESULTS_PATH.name}")
    args = parser.parse_args(argv)

    load_dotenv()
    try:
        client = openai.OpenAI()
    except openai.OpenAIError as exc:
        print(f"Cannot create the OpenAI client: {exc}", file=sys.stderr)
        return 2

    is_tty = sys.stderr.isatty()

    def on_progress(idx: int, total: int, scenario: Scenario, result: ScenarioResult | None) -> None:
        if result is None:
            _render_progress(idx - 1, total, f"Running: {scenario.name}...", is_tty=is_tty)
        else:
            tag = "PASS" if result.passed else "FAIL"
            _render_progress(idx, total, f"{tag}: {scenario.name} ({result.latency_ms:.0f}ms)", is_tty=is_tty)

    run = run_suite(client, reasoning_effort=args.reasoning_effort, scenario_ids=args.scenario, on_progress=on_progress)
    if is_tty:
        sys.stderr.write("\r\033[2K")
        sys.stderr.flush()
    print_report(run)

    if args.scenario and not args.no_save:
        print("\nPartial run, not saved (the Evals tab shows the last full run).")
    elif not args.no_save:
        save_run(run)
        print(f"\nSaved to {RESULTS_PATH.relative_to(RESULTS_PATH.parents[1])}")
    return 0 if run.passed_count == run.total_count else 1


if __name__ == "__main__":
    sys.exit(main())
