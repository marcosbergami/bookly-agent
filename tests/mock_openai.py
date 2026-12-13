"""A scripted fake of the OpenAI Responses API, built from the real SDK types.

Using the SDK's own models means a renamed or missing field in the installed
openai package breaks these tests instead of silently passing.
"""

from __future__ import annotations

import json
from typing import Any

from openai.types.responses import (
    Response,
    ResponseFunctionToolCall,
    ResponseOutputMessage,
    ResponseOutputText,
    ResponseUsage,
)
from openai.types.responses.response_usage import (
    InputTokensDetails,
    OutputTokensDetails,
)


def tool_call(name: str, arguments: dict[str, Any] | str, call_id: str = "call_1") -> ResponseFunctionToolCall:
    raw = arguments if isinstance(arguments, str) else json.dumps(arguments)
    return ResponseFunctionToolCall(arguments=raw, call_id=call_id, name=name, type="function_call")


def message(text: str) -> ResponseOutputMessage:
    return ResponseOutputMessage(
        id="msg_1",
        content=[ResponseOutputText(annotations=[], text=text, type="output_text")],
        role="assistant",
        status="completed",
        type="message",
    )


def response(
    *items: Any,
    input_tokens: int = 1000,
    cached: int = 0,
    cache_write: int = 0,
    output_tokens: int = 100,
    reasoning: int = 0,
) -> Response:
    usage = ResponseUsage(
        input_tokens=input_tokens,
        input_tokens_details=InputTokensDetails(cached_tokens=cached, cache_write_tokens=cache_write),
        output_tokens=output_tokens,
        output_tokens_details=OutputTokensDetails(reasoning_tokens=reasoning),
        total_tokens=input_tokens + output_tokens,
    )
    return Response.model_construct(
        id="resp_test", object="response", status="completed", model="gpt-6-luna", output=list(items), usage=usage
    )


def reply(text: str, **usage: Any) -> Response:
    return response(message(text), **usage)


def calls(*specs: tuple[str, dict[str, Any] | str], **usage: Any) -> Response:
    """A response containing one or more tool calls: calls(("get_order_details", {...}), ...)."""
    items = [tool_call(name, args, call_id=f"call_{i + 1}") for i, (name, args) in enumerate(specs)]
    return response(*items, **usage)


class FakeResponses:
    def __init__(self, script: list[Any], repeat_last: bool = False):
        self.script = list(script)
        self.repeat_last = repeat_last
        self.requests: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.requests.append({**kwargs, "input": list(kwargs["input"])})
        if not self.script:
            raise AssertionError("The fake client ran out of scripted responses.")
        step = self.script[0] if (self.repeat_last and len(self.script) == 1) else self.script.pop(0)
        if isinstance(step, Exception):
            raise step
        return step(kwargs) if callable(step) else step


class FakeClient:
    def __init__(self, script: list[Any], repeat_last: bool = False):
        self.responses = FakeResponses(script, repeat_last)

    @property
    def requests(self) -> list[dict[str, Any]]:
        return self.responses.requests
