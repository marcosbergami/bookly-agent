"""Interactive CLI for the Bookly agent: python -m src.cli. Needs OPENAI_API_KEY in .env or the environment."""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Callable
from datetime import date

from dotenv import load_dotenv

from src.agent import BooklyAgent
from src.config import resolve_model, resolve_reasoning_effort
from src.customer_gen import generate_customer
from src.store import BooklyStore
from src.trace import TurnTrace

PERSONAS: list[tuple[str, str | None]] = [
    ("Sarah (CUST-1001)", "CUST-1001"),
    ("David (CUST-1002)", "CUST-1002"),
    ("Maya (CUST-1003)", "CUST-1003"),
]
GUEST_LABEL = "Guest (not signed in)"
RANDOM_LABEL = "Generate random customer (uses the API)"

HELP = """Commands:
  /trace    show the full trace of the last turn
  /orders   list the current customer's orders
  /switch   choose a different customer or guest
  /reset    clear the conversation and restore the seed data
  /help     show this list
  /quit     exit"""


def format_trace_summary(trace: TurnTrace) -> str:
    """One line, for example:
    [gpt-6-luna | low | 1.2s | tools: lookup_customer_orders | cached: 1200/1450 tok | $0.0002]
    """
    tools = ", ".join(c.tool_name for c in trace.tool_calls) or "none"
    u = trace.usage
    return (
        f"[{trace.model} | {trace.reasoning_effort} | {trace.latency_ms / 1000:.1f}s | tools: {tools} | "
        f"cached: {u.cached_input_tokens}/{u.input_tokens} tok | ${u.estimated_cost_usd:.4f}]"
    )


def format_trace_detail(trace: TurnTrace) -> str:
    u = trace.usage
    lines = [
        f"Turn {trace.turn_id} | mode: {trace.mode} | customer: {trace.customer_id or 'guest'}",
        f"LLM rounds: {trace.llm_rounds}{' (hit the round limit)' if trace.hit_round_limit else ''}"
        f" | escalated: {'yes' if trace.escalated else 'no'}",
        f"Tokens: input {u.input_tokens} (cached {u.cached_input_tokens}, cache writes {u.cache_write_tokens}), "
        f"output {u.output_tokens} (reasoning {u.reasoning_tokens}) | cost ${u.estimated_cost_usd:.6f}",
    ]
    if not trace.tool_calls:
        lines.append("Tool calls: none")
    for i, call in enumerate(trace.tool_calls, 1):
        status = "ok" if call.ok else f"error ({call.error_code})"
        lines.append(f"  {i}. {call.tool_name} {call.arguments} -> {status} in {call.duration_ms:.1f} ms")
        if call.ignored_arguments:
            lines.append(f"     ignored undeclared arguments: {', '.join(call.ignored_arguments)}")
        if call.guardrail_triggered:
            lines.append(f"     guardrail: {call.guardrail_reason}")
    return "\n".join(lines)


def format_orders(store: BooklyStore, customer_id: str | None) -> str:
    if customer_id is None:
        return "Guest mode: there is no account. Ask for an order ID and the checkout email."
    orders = store.orders_for_customer(customer_id)
    if not orders:
        return "No orders."
    lines = []
    for o in orders:
        items = ", ".join(f"{i.item_id} {i.title}{' (final sale)' if i.is_final_sale else ''}" for i in o.items)
        lines.append(f"{o.order_id} | {o.status.value} | ${o.total:.2f} | {items}")
    return "\n".join(lines)


def choose_persona(
    store: BooklyStore, read_line: Callable[[str], str], write: Callable[[str], None], client=None
) -> str | None:
    options = [label for label, _ in PERSONAS] + [GUEST_LABEL, RANDOM_LABEL]
    while True:
        write("\nWho is contacting support?")
        for i, label in enumerate(options, 1):
            write(f"  {i}. {label}")
        choice = read_line("Choose: ").strip()
        if not choice.isdigit() or not 1 <= int(choice) <= len(options):
            write("Please enter a number from the list.")
            continue
        index = int(choice) - 1
        if index < len(PERSONAS):
            return PERSONAS[index][1]
        if options[index] == GUEST_LABEL:
            return None
        try:
            result = generate_customer(store, client=client)
        except Exception as exc:
            write(f"Could not generate a customer: {exc}")
            continue
        customer = result["customer"]
        write(f"Generated {customer['name']} ({customer['customer_id']}, {customer['email']}).")
        return customer["customer_id"]


def run_cli(
    store: BooklyStore,
    *,
    client=None,
    model: str | None = None,
    reasoning_effort: str | None = None,
    today: date | None = None,
    read_line: Callable[[str], str] = input,
    write: Callable[[str], None] = print,
) -> None:
    def new_agent(customer_id: str | None) -> BooklyAgent:
        return BooklyAgent(
            store, customer_id, client=client, model=model, reasoning_effort=reasoning_effort, today=today
        )

    write("Bookly support smoke test. Type /help for commands.")
    agent = new_agent(choose_persona(store, read_line, write, client))
    write(f"Model {agent.model}, reasoning {agent.reasoning_effort}, mode {agent.mode}. Say hello!")

    while True:
        try:
            line = read_line("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            write("")
            return
        if not line:
            continue
        if line.startswith("/"):
            command = line.split()[0].lower()
            if command in ("/quit", "/exit"):
                return
            if command == "/help":
                write(HELP)
            elif command == "/trace":
                write(format_trace_detail(agent.traces[-1]) if agent.traces else "No turns yet.")
            elif command == "/orders":
                write(format_orders(store, agent.customer_id))
            elif command == "/switch":
                agent = new_agent(choose_persona(store, read_line, write, client))
                write(f"Switched to {agent.customer_id or 'guest'}.")
            elif command == "/reset":
                agent.reset_conversation(reset_store=True, clear_traces=True)
                write("Conversation cleared and seed data restored.")
            else:
                write(f"Unknown command {command}. Type /help.")
            continue
        try:
            trace = agent.send(line)
        except Exception as exc:
            write(f"Error talking to the model: {exc}")
            continue
        write(f"\nBookly: {trace.assistant_reply}")
        write(format_trace_summary(trace))


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Chat with the Bookly support agent.")
    parser.add_argument("--model", default=None, help="Defaults to OPENAI_MODEL, then gpt-6-luna.")
    parser.add_argument("--effort", default=None, help="none, low, medium, or high. Defaults to OPENAI_REASONING_EFFORT, then low.")
    args = parser.parse_args(argv)

    if not os.getenv("OPENAI_API_KEY"):
        print("OPENAI_API_KEY is not set. Copy .env.example to .env and add your key.", file=sys.stderr)
        return 1
    try:
        model = resolve_model(args.model)
        effort = resolve_reasoning_effort(args.effort)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 2

    run_cli(BooklyStore(), model=model, reasoning_effort=effort)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
