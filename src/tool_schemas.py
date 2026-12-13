"""Function-tool schemas exposed to the model, and argument validation.

customer_id is deliberately not a parameter of any schema. The agent injects it from
server-side session state, so neither the model nor a prompt injection can choose whose
account a tool acts on. Guests get a smaller tool set.

Schemas are strict: every property is required, optional values are nullable, and
additionalProperties is false.
"""

from __future__ import annotations

import copy
from typing import Any

PRIORITIES = ["low", "normal", "high", "urgent"]

_ORDER_ID = {"type": "string", "description": "Order ID such as ORD-1001."}
_ITEM_IDS = {
    "type": ["array", "null"],
    "items": {"type": "string"},
    "description": "Item IDs (such as ITEM-107) to include, or null for the whole order.",
}


def _tool(name: str, description: str, properties: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "function",
        "name": name,
        "description": description,
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": properties,
            "required": list(properties),
            "additionalProperties": False,
        },
    }


_LOOKUP_ORDERS = _tool(
    "lookup_customer_orders",
    "List all orders for the signed-in customer, newest first. Use it to find out which orders exist.",
    {},
)
_GET_ORDER = _tool(
    "get_order_details",
    "Get full details for one of the signed-in customer's orders: status, tracking, dates, and items with item_id.",
    {"order_id": _ORDER_ID},
)
_CHECK_ELIGIBILITY = _tool(
    "check_return_eligibility",
    "Check which items on one of the signed-in customer's orders can be returned. Always call this before "
    "offering a refund. Dates and the 30-day window are computed by the server.",
    {"order_id": _ORDER_ID, "item_ids": _ITEM_IDS},
)
_CREATE_RETURN = _tool(
    "create_return_refund",
    "Create a return and refund for eligible items. Only call after the customer explicitly confirmed, in their "
    "latest message, the exact items and refund amount you described.",
    {
        "order_id": _ORDER_ID,
        "item_ids": _ITEM_IDS,
        "reason": {"type": "string", "description": "Short reason for the return, in the customer's words."},
        "customer_confirmed": {
            "type": "boolean",
            "description": "True only if the customer explicitly confirmed this return in their latest message.",
        },
    },
)
_ESCALATE_AUTH = _tool(
    "escalate_to_human",
    "Open a ticket for a human support agent. Use when policy requires it or the customer asks for a human.",
    {
        "summary": {"type": "string", "description": "Self-contained summary of the issue and what was tried."},
        "order_id": {"type": ["string", "null"], "description": "Related order ID, or null."},
        "priority": {"type": "string", "enum": PRIORITIES, "description": "Use normal unless urgent or time sensitive."},
    },
)
_LOOKUP_GUEST = _tool(
    "lookup_guest_order",
    "Verify and look up a guest order. Needs BOTH the order ID and the email used at checkout.",
    {
        "order_id": _ORDER_ID,
        "email": {"type": "string", "description": "Email address used at checkout."},
    },
)
_ESCALATE_GUEST = _tool(
    "escalate_to_human",
    "Open a ticket for a human support agent. Use when the customer asks for a human or you cannot help. "
    "Mention any order ID in the summary text.",
    {
        "summary": {"type": "string", "description": "Self-contained summary of the issue and what was tried."},
        "priority": {"type": "string", "enum": PRIORITIES, "description": "Use normal unless urgent or time sensitive."},
    },
)

AUTHENTICATED_TOOLS: list[dict[str, Any]] = [
    _LOOKUP_ORDERS,
    _GET_ORDER,
    _CHECK_ELIGIBILITY,
    _CREATE_RETURN,
    _ESCALATE_AUTH,
]
GUEST_TOOLS: list[dict[str, Any]] = [_LOOKUP_GUEST, _ESCALATE_GUEST]


def tool_schemas(authenticated: bool) -> list[dict[str, Any]]:
    return copy.deepcopy(AUTHENTICATED_TOOLS if authenticated else GUEST_TOOLS)


def _type_ok(value: Any, expected: str) -> bool:
    if expected == "null":
        return value is None
    if expected == "string":
        return isinstance(value, str)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "array":
        return isinstance(value, list)
    return True


def validate_arguments(schema: dict[str, Any], arguments: dict[str, Any]) -> tuple[dict[str, Any], list[str], str | None]:
    """Returns (clean_arguments, ignored_keys, error). Undeclared keys such as customer_id are dropped and reported."""
    properties = schema["parameters"]["properties"]
    ignored = sorted(k for k in arguments if k not in properties)
    clean = {k: v for k, v in arguments.items() if k in properties}

    for name, spec in properties.items():
        if name not in clean:
            return clean, ignored, f"Missing required argument: {name}."
        value = clean[name]
        types = spec["type"] if isinstance(spec["type"], list) else [spec["type"]]
        if not any(_type_ok(value, t) for t in types):
            return clean, ignored, f"Argument {name} must be of type {' or '.join(types)}."
        if "array" in types and isinstance(value, list) and not all(isinstance(v, str) for v in value):
            return clean, ignored, f"Argument {name} must be a list of strings."
        if "enum" in spec and value not in spec["enum"]:
            return clean, ignored, f"Argument {name} must be one of: {', '.join(spec['enum'])}."
    return clean, ignored, None
