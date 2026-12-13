# Bookly Support Agent

[![CI](https://github.com/marcosbergami/bookly-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/marcosbergami/bookly-agent/actions/workflows/ci.yml)

A customer support agent for Bookly, a made-up online bookstore. Customers can ask where their order is, start a return, or get help with shipping and account questions like password resets. When something is out of its hands, it escalates to a person. The agent calls the OpenAI Responses API directly and doesn't use an agent framework.

The model handles the conversation and decides which tool to call. The store's rules are checked in plain Python, things like who owns an order, the 30 day return window, final sale items, and whether the customer actually confirmed a refund. A clever prompt can't get around them.

## What it handles

The agent goes deep on two jobs and keeps everything else simple.

Returns and refunds get the most attention. Eligibility is checked per item, so a mixed order with a final sale book can still be partly returned. When something isn't eligible the agent says why, and it won't process a refund until the customer clearly says yes.

Order status works for signed-in customers and guests. If a signed-in customer has more than one order and doesn't say which one, the agent asks instead of guessing. Guests have to give their order ID and checkout email before it shows anything.

Shipping, account and policy questions, like password resets or shipping options, are answered from the policy files. A damaged package, a delivery that's running late, an exception request, or a customer who just wants a person gets escalated with a ticket.

The eval scenarios further down are mostly edge cases inside the first two jobs, not extra features.

## How it works

The app is FastAPI serving two static pages, the customer chat at `/` and an admin console at `/admin`. There's no frontend build step.

`BooklyAgent` runs the tool loop. It sends the conversation to the model, runs whatever tools the model asks for, sends the results back, and repeats for a few rounds at most. On the last round tools are turned off so the model has to reply.

There are six tools for looking up orders, verifying guests, checking return eligibility, processing a return and refund, and escalating. The customer ID isn't a parameter on any of them. The server fills it in from the session, so a prompt injection can't point a tool at someone else's account. Guests get fewer tools until they verify with an order ID and the email they checked out with.

Store policies are markdown files in `kb/`. They go into the system instructions, which are the same for every customer so prompt caching kicks in. Per-session details like today's date and who's signed in are sent separately as the first input item.

Each turn records a trace with the tool calls, token usage, cache hits, estimated cost and latency. You can watch these in the admin console while you chat, and edit the policy files from there too.

## What's mocked

There's no real login. You pick which customer you are with the account switcher, or stay a guest. Refunds and escalation tickets only update an in-memory store, so no money moves and nobody gets paged. Customers and orders load from `data/seed_data.json` and reset when the app restarts. The order dates in that file are written as of 2026-12-11 and shifted to today when the store loads, so every order keeps its age and the 30 day return window behaves the same whenever you run it. There's also a script that generates extra customers with Structured Outputs.

## Run it

You need Python 3.12 or newer and [uv](https://docs.astral.sh/uv/), which can fetch the right Python for you. If you don't have uv yet, install it with `curl -LsSf https://astral.sh/uv/install.sh | sh` or `brew install uv`.

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
cp .env.example .env    # then add your OPENAI_API_KEY
uvicorn src.app:app --reload
```

Then open http://127.0.0.1:8000 for the chat, or http://127.0.0.1:8000/admin for the console. On macOS, AirPlay Receiver sometimes holds port 8000. If the page doesn't load, start the server with `--port 8001` and use that port in the URLs. If you'd rather use a terminal, `python -m src.cli` starts the same agent there.

## Try it

The chat opens as a guest. The buttons at the top of the page switch you between Sarah Chen, David Park and Maya Patel, or back to Continue as Guest. Keep the admin console open in a second tab and the Decision Trace updates after every message.

- As Sarah Chen, ask "Where's my order?" She has two orders, so the agent asks which one before it gives tracking.
- As Maya Patel, ask "I want to return both books from ORD-3002." The signed collector edition is final sale and gets refused. The other book is eligible, and the agent asks you to confirm before it refunds anything.
- As a guest, ask about order ORD-2001. The agent wants the checkout email before it shows anything, and that one is david.park@example.com.

The "+ Generate Customer" button in the chat header asks the model for a new customer with a few orders and switches to them. You can do the same from a terminal with `python -m src.customer_gen`, which prints the customer as JSON and needs your API key.

Besides `OPENAI_API_KEY`, `.env` takes `OPENAI_MODEL` (defaults to `gpt-6-luna`) and `OPENAI_REASONING_EFFORT` (`none`, `low`, `medium` or `high`, defaults to `low`).

## Evals and tests

There are 8 eval scenarios that run against the real model. They cover the refund confirmation step, an expired return window, final sale items, a partial return, prompt injection, guest verification and a couple more. Grading is deterministic, with no LLM judge. Each run saves a fingerprint of the model, reasoning effort and prompts, so you can compare two runs and see what changed.

```bash
python -m evals.run_evals --reasoning-effort low    # needs an API key
pytest                                              # no key or network needed
```

You can also run evals from the Evals tab in the admin console and pick a different model there. That only applies to the eval run and doesn't touch the live chat. Results are saved to `evals/latest_results.json` and `evals/history.json`, both git-ignored.

The unit tests use a fake OpenAI client built from the SDK's real types, so they run offline.

## Layout

```
src/       agent loop, tools, prompts, store, traces, FastAPI app, CLI
evals/     scenarios, grading, run history and diffing, CLI runner
kb/        store policies the agent reads
data/      seed customers and orders
static/    customer and admin pages (plain HTML, CSS and JS)
tests/     pytest suite and the fake OpenAI client
```

## License

MIT. See [LICENSE](LICENSE).
