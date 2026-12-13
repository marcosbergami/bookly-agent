"""Observability models: one TurnTrace per customer message, JSON-serializable for the admin console."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class ModelPricing(BaseModel):
    """USD per 1M tokens."""

    input: float
    cached_input: float
    cache_write: float
    output: float


# Verified December 2026 (OpenAI model page). Cache reads cost 0.05x to 0.1x the input rate,
# cache writes 1.25x. Reasoning tokens are billed as output tokens.
MODEL_PRICING: dict[str, ModelPricing] = {
    "gpt-6-luna": ModelPricing(input=0.10, cached_input=0.01, cache_write=0.125, output=0.50),
    "gpt-6.1-terra": ModelPricing(input=1.00, cached_input=0.05, cache_write=1.25, output=5.00),
    "gpt-6.3-astra": ModelPricing(input=8.00, cached_input=0.40, cache_write=10.00, output=40.00),
}


def pricing_for(model: str) -> ModelPricing | None:
    return MODEL_PRICING.get(model)


class TokenUsage(BaseModel):
    input_tokens: int = 0
    cached_input_tokens: int = 0
    cache_write_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    estimated_cost_usd: float = 0.0

    def add(self, other: TokenUsage) -> None:
        self.input_tokens += other.input_tokens
        self.cached_input_tokens += other.cached_input_tokens
        self.cache_write_tokens += other.cache_write_tokens
        self.output_tokens += other.output_tokens
        self.reasoning_tokens += other.reasoning_tokens
        self.estimated_cost_usd = round(self.estimated_cost_usd + other.estimated_cost_usd, 8)


def estimate_cost_usd(
    model: str,
    input_tokens: int,
    cached_input_tokens: int,
    output_tokens: int,
    cache_write_tokens: int = 0,
) -> float:
    """Estimated cost in USD. Returns 0.0 for models missing from MODEL_PRICING.

    input_tokens includes cached and cache-write tokens. output_tokens includes
    reasoning tokens.
    """
    price = pricing_for(model)
    if price is None:
        return 0.0
    uncached = max(0, input_tokens - cached_input_tokens - cache_write_tokens)
    total = (
        uncached * price.input
        + cached_input_tokens * price.cached_input
        + cache_write_tokens * price.cache_write
        + output_tokens * price.output
    ) / 1_000_000
    return round(total, 8)


class ToolCallTrace(BaseModel):
    call_id: str
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    ignored_arguments: list[str] = Field(default_factory=list)
    result: dict[str, Any] = Field(default_factory=dict)
    ok: bool
    guardrail_triggered: bool = False
    guardrail_reason: str | None = None
    error_code: str | None = None
    duration_ms: float = 0.0


class TurnTrace(BaseModel):
    turn_id: str
    timestamp: str
    session_id: str
    customer_id: str | None
    mode: Literal["authenticated", "guest"]
    user_message: str
    assistant_reply: str
    model: str
    reasoning_effort: str
    latency_ms: float
    llm_rounds: int
    usage: TokenUsage
    tool_calls: list[ToolCallTrace] = Field(default_factory=list)
    escalated: bool = False
    hit_round_limit: bool = False


# Errors that mean the model sent a malformed call, not that a business rule fired.
NON_GUARDRAIL_ERRORS = frozenset({"invalid_arguments", "unknown_tool", "tool_error"})


def evaluate_guardrail(tool_name: str, result: dict[str, Any]) -> tuple[bool, str | None]:
    """Decide whether a tool result means a hard guardrail blocked something.

    - Any ok=False result is a guardrail hit, except malformed calls.
    - check_return_eligibility succeeds (ok=True) but can still report that
      items are ineligible; that counts as a guardrail hit too.
    """
    if result.get("ok") is not True:
        code = result.get("error_code")
        if code in NON_GUARDRAIL_ERRORS:
            return False, None
        return True, f"{code}: {result.get('error', 'blocked')}"
    if tool_name == "check_return_eligibility":
        ineligible = result.get("ineligible_items") or []
        if result.get("eligible") is False or ineligible:
            codes = sorted({i.get("reason_code", "unknown") for i in ineligible}) or [
                result.get("reason_code", "ineligible")
            ]
            return True, f"ineligible items ({', '.join(codes)}): {result.get('reason', '')}".strip()
    return False, None
