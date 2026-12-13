"""Support tools. The model picks a tool and its arguments; every business rule is enforced here.

Expected business errors are returned as {"ok": False, "error_code": ...} rather than raised,
so the model can explain them. The store and customer_id are injected by the agent, never
taken from the model's arguments.
"""

from __future__ import annotations

from datetime import date, datetime, timezone
from decimal import Decimal
from typing import Any, get_args

from pydantic import TypeAdapter, ValidationError

from src.models import (
    EligibleItem,
    EscalationPriority,
    EscalationRecord,
    IneligibleItem,
    Order,
    OrderStatus,
    ReturnEligibilityResult,
    ReturnRecord,
    money,
)
from src.store import BooklyStore

RETURN_WINDOW_DAYS = 30
REFUND_TIMELINE = "5-7 business days"
VALID_PRIORITIES = set(get_args(EscalationPriority))
_PRIORITY_ADAPTER = TypeAdapter(EscalationPriority)
MAX_REASON_LENGTH = 500
DELIVERED_STATUSES = {OrderStatus.DELIVERED, OrderStatus.PARTIALLY_RETURNED, OrderStatus.RETURNED}

CUSTOMER_NOT_FOUND_MESSAGE = (
    "No signed-in customer was found. Ask the customer to sign in, or verify a guest "
    "order with the order ID and the email used at checkout."
)
GUEST_VERIFICATION_ERROR = (
    "We could not verify that order. Please check the order ID and the email address used at "
    "checkout, or sign in to your Bookly account."
)


def _error(error_code: str, message: str, **extra: Any) -> dict[str, Any]:
    return {"ok": False, "error_code": error_code, "error": message, **extra}


def _normalize_order_id(order_id: str | None) -> str:
    return (order_id or "").strip().upper()


def _normalize_item_id(item_id: Any) -> str:
    return item_id.strip().upper() if isinstance(item_id, str) else ""


def _normalize_customer_id(customer_id: Any) -> str | None:
    if not isinstance(customer_id, str) or not customer_id.strip():
        return None
    return customer_id.strip().upper()


def _order_summary(order: Order, store: BooklyStore) -> dict[str, Any]:
    returned = store.returned_item_ids(order.order_id)
    data = order.model_dump(mode="json")
    data["items"] = [
        {
            "item_id": item.item_id,
            "title": item.title,
            "author": item.author,
            "format": item.format.value,
            "unit_price": item.unit_price,
            "quantity": item.quantity,
            "is_final_sale": item.is_final_sale,
            "returned": item.item_id in returned,
        }
        for item in order.items
    ]
    return data


def _resolve_owned_order(
    store: BooklyStore, customer_id: str | None, order_id: str | None
) -> tuple[Order | None, dict[str, Any] | None]:
    """Return (order, None) if the customer owns it, else (None, error).

    Someone else's order gets the same error as a missing one, so existence never leaks.
    """
    customer_id = _normalize_customer_id(customer_id)
    if store.get_customer(customer_id) is None:
        return None, _error("customer_not_found", CUSTOMER_NOT_FOUND_MESSAGE)
    normalized = _normalize_order_id(order_id)
    order = store.get_order(normalized)
    if order is None or order.customer_id.upper() != customer_id:
        return None, _error(
            "order_not_found_for_customer",
            f"Order {normalized or '(missing)'} was not found on this customer's account.",
            order_id=normalized,
        )
    return order, None


def lookup_customer_orders(store: BooklyStore, customer_id: str) -> dict[str, Any]:
    customer_id = _normalize_customer_id(customer_id)
    customer = store.get_customer(customer_id)
    if customer is None:
        return _error("customer_not_found", CUSTOMER_NOT_FOUND_MESSAGE, customer_id=customer_id)
    orders = store.orders_for_customer(customer.customer_id)
    return {
        "ok": True,
        "customer_id": customer.customer_id,
        "customer_name": customer.name,
        "order_count": len(orders),
        "multiple_orders": len(orders) > 1,
        "orders": [
            {
                "order_id": o.order_id,
                "status": o.status.value,
                "placed_at": o.placed_at.isoformat(),
                "delivered_at": o.delivered_at.isoformat() if o.delivered_at else None,
                "estimated_delivery": o.estimated_delivery.isoformat() if o.estimated_delivery else None,
                "item_titles": [i.title for i in o.items],
                "total": o.total,
            }
            for o in orders
        ],
    }


def get_order_details(store: BooklyStore, customer_id: str, order_id: str) -> dict[str, Any]:
    order, error = _resolve_owned_order(store, customer_id, order_id)
    if error:
        return error
    assert order is not None
    return {"ok": True, "order": _order_summary(order, store)}


def lookup_guest_order(store: BooklyStore, order_id: str, email: str) -> dict[str, Any]:
    """Every failure (blank field, unknown order, wrong email) returns the same error, so a guest learns nothing about which part was wrong."""
    normalized_order = _normalize_order_id(order_id if isinstance(order_id, str) else None)
    normalized_email = email.strip().lower() if isinstance(email, str) else ""
    failure = _error("order_verification_failed", GUEST_VERIFICATION_ERROR)

    if not normalized_order or not normalized_email:
        return failure

    order = store.get_order(normalized_order)
    if order is None:
        return failure
    owner = store.get_customer(order.customer_id)
    if owner is None or owner.email.strip().lower() != normalized_email:
        return failure

    return {"ok": True, "verified_as": "guest", "order": _order_summary(order, store)}


def _item_view(item) -> dict[str, Any]:
    return {"item_id": item.item_id, "title": item.title, "price": item.line_total}


def _select_requested_items(
    order: Order, item_ids: Any
) -> tuple[list[Any], dict[str, Any] | None]:
    if item_ids is None:
        return list(order.items), None
    if isinstance(item_ids, str):
        item_ids = [item_ids]
    if not isinstance(item_ids, (list, tuple)):
        return [], _error(
            "invalid_item_ids",
            "item_ids must be a list of item IDs, or omitted to evaluate the whole order.",
            order_id=order.order_id,
        )
    normalized_ids: list[str] = []
    for raw in item_ids:
        nid = _normalize_item_id(raw)
        if not nid:
            return [], _error(
                "invalid_item_ids",
                "Every entry in item_ids must be a non-empty item ID string.",
                order_id=order.order_id,
            )
        if nid in normalized_ids:
            return [], _error(
                "duplicate_item_ids",
                f"Item ID {nid} was listed more than once. List each item only once.",
                order_id=order.order_id,
            )
        normalized_ids.append(nid)
    if not normalized_ids:
        return [], _error(
            "no_items_specified",
            f"No item IDs were provided for order {order.order_id}.",
            order_id=order.order_id,
        )
    unknown = [nid for nid in normalized_ids if order.get_item(nid) is None]
    if unknown:
        return [], _error(
            "item_not_found_on_order",
            f"Item ID(s) {', '.join(unknown)} do not belong to order {order.order_id}. "
            f"Items on this order: {', '.join(i.item_id for i in order.items)}.",
            order_id=order.order_id,
            unknown_item_ids=unknown,
        )
    return [order.get_item(nid) for nid in normalized_ids], None


def _all_ineligible(
    order: Order, requested: list[Any], base: dict[str, Any], code: str, reason: str, requires_human: bool = False
) -> ReturnEligibilityResult:
    return ReturnEligibilityResult(
        eligible=False,
        partial_eligible=False,
        reason_code=code,
        reason=reason,
        ineligible_items=[IneligibleItem(**_item_view(i), reason_code=code, reason=reason) for i in requested],
        requires_human=requires_human,
        **base,
    )


def _check_delivered(order: Order, requested: list[Any], base: dict[str, Any]) -> ReturnEligibilityResult | None:
    if order.status not in DELIVERED_STATUSES or order.delivered_at is None:
        return _all_ineligible(
            order,
            requested,
            base,
            "not_delivered",
            f"Order {order.order_id} has not been delivered yet (status: {order.status.value}), "
            "so it cannot be returned.",
        )
    return None


def _check_return_window(
    order: Order, requested: list[Any], base: dict[str, Any], days_since_delivery: int
) -> ReturnEligibilityResult | None:
    if days_since_delivery > RETURN_WINDOW_DAYS:
        return _all_ineligible(
            order,
            requested,
            base,
            "window_expired",
            f"Order {order.order_id} was delivered {days_since_delivery} days ago, which is past "
            f"the {RETURN_WINDOW_DAYS}-day return window.",
            requires_human=True,
        )
    return None


def _check_item(
    item: Any, already_returned: set[str]
) -> tuple[EligibleItem | None, IneligibleItem | None]:
    if item.item_id in already_returned:
        return None, IneligibleItem(
            **_item_view(item),
            reason_code="already_returned",
            reason=f"{item.title} ({item.item_id}) has already been returned.",
        )
    if item.is_final_sale:
        return None, IneligibleItem(
            **_item_view(item),
            reason_code="final_sale",
            reason=(
                f"{item.title} ({item.item_id}) is a final-sale item and is non-returnable. "
                "If it arrived damaged, offer a replacement or escalate to a human agent."
            ),
        )
    return EligibleItem(**_item_view(item)), None


def _summarize_items(
    order: Order,
    eligible_items: list[EligibleItem],
    ineligible_items: list[IneligibleItem],
    days_since_delivery: int,
) -> tuple[str, str]:
    if eligible_items and not ineligible_items:
        return "eligible", (
            f"{len(eligible_items)} item(s) on order {order.order_id} can be returned: delivered "
            f"{days_since_delivery} days ago, within the {RETURN_WINDOW_DAYS}-day window."
        )
    if eligible_items:
        blocked = ", ".join(f"{i.title} ({i.reason_code})" for i in ineligible_items)
        return "partial_eligible", (
            f"Some items on order {order.order_id} can be returned. Eligible: "
            f"{', '.join(i.title for i in eligible_items)}. Not eligible: {blocked}."
        )
    codes = {i.reason_code for i in ineligible_items}
    code = codes.pop() if len(codes) == 1 else "no_eligible_items"
    return code, f"No requested item on order {order.order_id} can be returned. " + " ".join(
        i.reason for i in ineligible_items
    )


def _evaluate_return(
    store: BooklyStore,
    customer_id: str,
    order_id: str,
    item_ids: list[str] | None,
    today: date | None,
) -> tuple[ReturnEligibilityResult | None, dict[str, Any] | None]:
    """Order-level gates first (ownership, delivered, return window), then each item for already returned and final sale."""
    today = today or date.today()
    order, error = _resolve_owned_order(store, customer_id, order_id)
    if error:
        return None, error
    assert order is not None

    requested, error = _select_requested_items(order, item_ids)
    if error:
        return None, error

    base: dict[str, Any] = {
        "order_id": order.order_id,
        "customer_id": order.customer_id,
        "return_window_days": RETURN_WINDOW_DAYS,
    }

    blocked = _check_delivered(order, requested, base)
    if blocked:
        return blocked, None

    days_since_delivery = (today - order.delivered_at).days
    base["days_since_delivery"] = days_since_delivery
    blocked = _check_return_window(order, requested, base, days_since_delivery)
    if blocked:
        return blocked, None

    already_returned = store.returned_item_ids(order.order_id)
    eligible_items: list[EligibleItem] = []
    ineligible_items: list[IneligibleItem] = []
    for item in requested:
        ok_item, bad_item = _check_item(item, already_returned)
        if ok_item is not None:
            eligible_items.append(ok_item)
        if bad_item is not None:
            ineligible_items.append(bad_item)

    code, reason = _summarize_items(order, eligible_items, ineligible_items, days_since_delivery)
    return ReturnEligibilityResult(
        eligible=bool(eligible_items),
        partial_eligible=bool(eligible_items and ineligible_items),
        reason_code=code,
        reason=reason,
        eligible_items=eligible_items,
        ineligible_items=ineligible_items,
        refundable_amount=money(sum(Decimal(str(i.price)) for i in eligible_items)),
        requires_human=any(i.reason_code == "final_sale" for i in ineligible_items),
        **base,
    ), None


def check_return_eligibility(
    store: BooklyStore,
    customer_id: str,
    order_id: str,
    item_ids: list[str] | None = None,
    today: date | None = None,
) -> dict[str, Any]:
    """Which items on an order can be returned. item_ids=None evaluates every item."""
    result, error = _evaluate_return(store, customer_id, order_id, item_ids, today)
    if error:
        return error
    assert result is not None
    return {"ok": True, **result.model_dump(mode="json")}


def create_return_refund(
    store: BooklyStore,
    customer_id: str,
    order_id: str,
    reason: str,
    customer_confirmed: bool = False,
    item_ids: list[str] | None = None,
    today: date | None = None,
) -> dict[str, Any]:
    """Return and refund some or all items on an order.

    Blocked unless customer_confirmed is exactly True. If item_ids names any ineligible item, the
    whole call is blocked. If item_ids is omitted, only the eligible items are returned and the
    rest are listed in excluded_ineligible_items.
    """
    if customer_confirmed is not True:
        return _error(
            "confirmation_required",
            "The return was not created because the customer has not explicitly confirmed it. "
            "Summarize the order, items, and refund amount, and ask the customer to confirm.",
            order_id=_normalize_order_id(order_id),
        )

    if not isinstance(reason, str) or not reason.strip():
        return _error(
            "reason_required",
            "The return was not created because no return reason was given. Ask the customer why "
            "they want to return the item(s).",
            order_id=_normalize_order_id(order_id),
        )
    reason = reason.strip()[:MAX_REASON_LENGTH]

    eligibility, error = _evaluate_return(store, customer_id, order_id, item_ids, today)
    if error:
        return error
    assert eligibility is not None

    if not eligibility.eligible:
        return _error(
            eligibility.reason_code,
            f"The return was not created. {eligibility.reason}",
            order_id=eligibility.order_id,
            eligibility=eligibility.model_dump(mode="json"),
        )

    explicit_selection = item_ids is not None
    if explicit_selection and eligibility.ineligible_items:
        names = ", ".join(
            f"{i.title} ({i.item_id}: {i.reason_code})" for i in eligibility.ineligible_items
        )
        return _error(
            "requested_item_ineligible",
            f"The return was not created because these requested item(s) cannot be returned: {names}. "
            "Ask the customer whether to return only the eligible item(s).",
            order_id=eligibility.order_id,
            ineligible_items=[i.model_dump(mode="json") for i in eligibility.ineligible_items],
            eligible_items=[i.model_dump(mode="json") for i in eligibility.eligible_items],
        )

    order = store.get_order(eligibility.order_id)
    assert order is not None

    returned_ids = [i.item_id for i in eligibility.eligible_items]
    record = ReturnRecord(
        return_id=store.next_return_id(),
        order_id=order.order_id,
        customer_id=order.customer_id,
        item_ids=returned_ids,
        reason=reason,
        refund_amount=eligibility.refundable_amount,
        created_at=datetime.now(timezone.utc),
    )
    store.add_return(record)

    all_returned = store.returned_item_ids(order.order_id)
    new_status = (
        OrderStatus.RETURNED
        if all(i.item_id.upper() in all_returned for i in order.items)
        else OrderStatus.PARTIALLY_RETURNED
    )
    store.set_order_status(order.order_id, new_status)

    excluded = (
        [i.model_dump(mode="json") for i in eligibility.ineligible_items]
        if not explicit_selection
        else []
    )
    message = (
        f"Return {record.return_id} created for {order.order_id}: "
        f"{', '.join(i.title for i in eligibility.eligible_items)}. A refund of "
        f"${record.refund_amount:.2f} will be issued to the original payment method within "
        f"{REFUND_TIMELINE}."
    )
    if excluded:
        message += " Not returned: " + ", ".join(
            f"{i['title']} ({i['reason_code']})" for i in excluded
        ) + "."

    return {
        "ok": True,
        "return_id": record.return_id,
        "order_id": order.order_id,
        "customer_id": order.customer_id,
        "returned_item_ids": returned_ids,
        "returned_items": [i.model_dump(mode="json") for i in eligibility.eligible_items],
        "excluded_ineligible_items": excluded,
        "refund_amount": record.refund_amount,
        "refund_method": record.refund_method,
        "refund_timeline": REFUND_TIMELINE,
        "order_status": new_status.value,
        "message": message,
    }


def escalate_to_human(
    store: BooklyStore,
    customer_id: str | None,
    summary: str,
    order_id: str | None = None,
    priority: str = "normal",
) -> dict[str, Any]:
    if not summary or not summary.strip():
        return _error("missing_summary", "An escalation needs a short summary of the issue.")

    try:
        priority = _PRIORITY_ADAPTER.validate_python((priority or "normal").strip().lower())
    except (ValidationError, AttributeError):
        return _error(
            "invalid_priority",
            f"Priority must be one of: {', '.join(sorted(VALID_PRIORITIES))}.",
        )

    if customer_id is not None:
        customer_id = _normalize_customer_id(customer_id)
        if store.get_customer(customer_id) is None:
            return _error("customer_not_found", f"Customer {customer_id} was not found.")

    normalized_order = _normalize_order_id(order_id) or None
    if normalized_order is not None:
        order = store.get_order(normalized_order)
        if order is None or (customer_id is not None and order.customer_id.upper() != customer_id):
            return _error(
                "order_not_found_for_customer",
                f"Order {normalized_order} was not found on this customer's account.",
                order_id=normalized_order,
            )

    record = EscalationRecord(
        ticket_id=store.next_ticket_id(),
        customer_id=customer_id,
        order_id=normalized_order,
        summary=summary.strip(),
        priority=priority,
        created_at=datetime.now(timezone.utc),
    )
    store.add_escalation(record)
    return {
        "ok": True,
        "ticket_id": record.ticket_id,
        "customer_id": record.customer_id,
        "order_id": record.order_id,
        "priority": record.priority,
        "status": record.status,
        "message": f"Escalation {record.ticket_id} created. A human support agent will follow up.",
    }


TOOLS = {
    "lookup_customer_orders": lookup_customer_orders,
    "get_order_details": get_order_details,
    "lookup_guest_order": lookup_guest_order,
    "check_return_eligibility": check_return_eligibility,
    "create_return_refund": create_return_refund,
    "escalate_to_human": escalate_to_human,
}
