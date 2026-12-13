"""Shared model configuration for the Bookly agent and the customer generator."""

from __future__ import annotations

import os

DEFAULT_MODEL = "gpt-6-luna"
DEFAULT_REASONING_EFFORT = "low"
REASONING_EFFORTS = ("none", "low", "medium", "high")

# Curated models for the Evals tab selector only; the live chat model stays DEFAULT_MODEL / OPENAI_MODEL.
# (id, tier, supported reasoning efforts). gpt-6.3-astra rejects reasoning effort "none".
EVAL_MODEL_CHOICES: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("gpt-6-luna", "Efficient", ("none", "low", "medium")),
    ("gpt-6.1-terra", "Mid-tier", ("none", "low", "medium")),
    ("gpt-6.3-astra", "Flagship", ("low", "medium")),
)
EVAL_MODEL_IDS = tuple(m[0] for m in EVAL_MODEL_CHOICES)


def resolve_model(model: str | None = None) -> str:
    """Explicit argument, then OPENAI_MODEL, then the default."""
    return (model or os.getenv("OPENAI_MODEL") or DEFAULT_MODEL).strip()


def resolve_reasoning_effort(effort: str | None = None) -> str:
    """Explicit argument, then OPENAI_REASONING_EFFORT, then the default. Validated."""
    value = (effort or os.getenv("OPENAI_REASONING_EFFORT") or DEFAULT_REASONING_EFFORT).strip().lower()
    if value not in REASONING_EFFORTS:
        raise ValueError(
            f"Invalid reasoning effort {value!r}. Use one of: {', '.join(REASONING_EFFORTS)}."
        )
    return value
