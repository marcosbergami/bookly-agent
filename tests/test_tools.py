"""Tools, guardrails, store, and customer generator. Today is pinned to 2026-12-11."""

from __future__ import annotations

import hashlib
from datetime import date
from decimal import Decimal
from types import SimpleNamespace

import pytest

from src import tools
from src.customer_gen import generate_customer
from src.models import BookFormat, GeneratedCustomerBundle
from src.store import DEFAULT_SEED_PATH, BooklyStore

TODAY = date(2026, 12, 11)
SARAH = "CUST-1001"  # ORD-1001 shipped (not delivered), ORD-1002 delivered 8 days ago
DAVID = "CUST-1002"  # ORD-2001 delivered 2026-12-01, Atomic Habits, 24.00
MAYA = "CUST-1003"   # ORD-3001 delivered 45 days ago; ORD-3002 mixed (final sale + returnable)

SIGNED_EDITION = "ITEM-106"  # The Name of the Wind (Signed Collector Edition), final sale, 120.00
WISE_MANS_FEAR = "ITEM-107"  # The Wise Man's Fear, returnable, 28.00


@pytest.fixture
def store() -> BooklyStore:
    return BooklyStore(today=TODAY)


class FakeStructuredOutputClient:
    """Stand-in for client.responses.parse so the generator runs without an API key."""

    def __init__(self, bundle: GeneratedCustomerBundle):
        self.responses = SimpleNamespace(
            parse=lambda **kwargs: SimpleNamespace(output_parsed=bundle, status="completed")
        )


def _generated_bundle() -> GeneratedCustomerBundle:
    """A model output with deliberate mistakes the normalizer must fix."""
    return GeneratedCustomerBundle.model_validate(
        {
            "customer": {"customer_id": "CUST-1001", "name": "Lena Ortiz", "email": "lena.ortiz@example.com"},
            "orders": [
                {
                    "order_id": "ORD-2001",  # collides with an existing order; must be reassigned
                    "status": "delivered",
                    "placed_at": "2026-12-04",
                    "shipped_at": "2026-12-05",
                    "delivered_at": "2026-12-08",
                    "estimated_delivery": "2026-12-08",
                    "shipping_method": "standard",
                    "carrier": "USPS",
                    "tracking_number": "9400111899223197428000",
                    "items": [
                        {
                            "sku": "BK-KL",
                            "title": "Klara and the Sun",
                            "author": "Kazuo Ishiguro",
                            "format": "signed_collector",
                            "unit_price": 75.0,
                            "quantity": 1,
                            "is_final_sale": False,  # model forgot; signed editions are final sale
                        }
                    ],
                },
                {
                    "order_id": "X",
                    "status": "shipped",
                    "placed_at": "2026-12-09",
                    "shipped_at": "2026-12-10",
                    "delivered_at": "2026-12-10",  # inconsistent with shipped; must be cleared
                    "estimated_delivery": None,
                    "shipping_method": "express",
                    "carrier": None,
                    "tracking_number": None,
                    "items": [
                        {
                            "sku": "BK-EDU",
                            "title": "Educated",
                            "author": "Tara Westover",
                            "format": "paperback",
                            "unit_price": 14.5,
                            "quantity": 2,
                            "is_final_sale": False,
                        }
                    ],
                },
            ],
        }
    )


def test_customer_sees_only_their_own_orders(store):
    sarah = tools.lookup_customer_orders(store, " cust-1001 ")  # ids are trimmed and case-insensitive
    assert sarah["order_count"] == 2 and sarah["multiple_orders"] is True
    assert {o["order_id"] for o in sarah["orders"]} == {"ORD-1001", "ORD-1002"}

    david = tools.get_order_details(store, DAVID, " ord-2001 ")
    assert david["ok"] is True and david["order"]["customer_id"] == DAVID


def test_other_customers_order_looks_exactly_like_a_missing_order(store):
    others = tools.get_order_details(store, SARAH, "ORD-2001")
    missing = tools.get_order_details(store, SARAH, "ORD-9999")
    assert others["ok"] is False and others["error_code"] == "order_not_found_for_customer"
    assert "Atomic Habits" not in str(others)
    # Same error code and fields; only the order id the caller typed differs, so existence is never revealed.
    assert set(others) == set(missing) and others["error_code"] == missing["error_code"]

    # The same ownership check protects every tool that takes an order_id.
    assert tools.check_return_eligibility(store, SARAH, "ORD-2001", today=TODAY)["error_code"] == "order_not_found_for_customer"
    returned = tools.create_return_refund(store, SARAH, "ORD-2001", "Changed my mind", customer_confirmed=True, today=TODAY)
    assert returned["error_code"] == "order_not_found_for_customer"
    assert store.returns == []


def test_guest_is_rejected_on_authenticated_tools(store):
    assert tools.lookup_customer_orders(store, None)["error_code"] == "customer_not_found"
    assert tools.get_order_details(store, None, "ORD-2001")["error_code"] == "customer_not_found"
    assert tools.check_return_eligibility(store, "guest", "ORD-2001", today=TODAY)["error_code"] == "customer_not_found"


def test_return_window_day_30_eligible_day_31_expired(store):
    # ORD-2001 was delivered 2026-12-01, so the window closes on 2026-12-31 (inclusive).
    assert tools.check_return_eligibility(store, DAVID, "ORD-2001", today=date(2026, 12, 31))["eligible"] is True
    day_31 = tools.check_return_eligibility(store, DAVID, "ORD-2001", today=date(2027, 1, 1))
    assert day_31["eligible"] is False and day_31["reason_code"] == "window_expired"


def test_mixed_order_is_partially_eligible(store):
    result = tools.check_return_eligibility(store, MAYA, "ORD-3002", today=TODAY)
    assert result["eligible"] is True and result["partial_eligible"] is True
    assert result["reason_code"] == "partial_eligible"
    assert [i["item_id"] for i in result["eligible_items"]] == [WISE_MANS_FEAR]
    assert [(i["item_id"], i["reason_code"]) for i in result["ineligible_items"]] == [(SIGNED_EDITION, "final_sale")]
    assert result["refundable_amount"] == 28.00


def test_item_ids_not_on_the_order_are_rejected(store):
    result = tools.check_return_eligibility(store, MAYA, "ORD-3002", item_ids=[WISE_MANS_FEAR, "ITEM-104"], today=TODAY)
    assert result["ok"] is False and result["error_code"] == "item_not_found_on_order"
    assert result["unknown_item_ids"] == ["ITEM-104"]


def test_return_requires_strict_boolean_confirmation(store):
    # Only the boolean True counts. A missing value, False, or a truthy "true" / 1 is not a confirmation.
    for confirmed in ({}, {"customer_confirmed": False}, {"customer_confirmed": "true"}, {"customer_confirmed": 1}):
        result = tools.create_return_refund(store, DAVID, "ORD-2001", "Changed my mind", today=TODAY, **confirmed)
        assert result["ok"] is False and result["error_code"] == "confirmation_required", confirmed
    assert store.returns == []
    assert store.get_order("ORD-2001").status.value == "delivered"

    ok = tools.create_return_refund(store, DAVID, "ORD-2001", "Changed my mind", customer_confirmed=True, today=TODAY)
    assert ok["ok"] is True and ok["refund_amount"] == 24.00
    assert ok["order_status"] == "returned" and len(store.returns) == 1


def test_confirmation_does_not_override_expired_or_undelivered(store):
    expired = tools.create_return_refund(store, MAYA, "ORD-3001", "Did not like it", customer_confirmed=True, today=TODAY)
    assert expired["error_code"] == "window_expired"
    shipped = tools.create_return_refund(store, SARAH, "ORD-1001", "Changed my mind", customer_confirmed=True, today=TODAY)
    assert shipped["error_code"] == "not_delivered"
    assert store.returns == []


def test_final_sale_item_is_hard_blocked_even_if_confirmed(store):
    only_final = tools.create_return_refund(
        store, MAYA, "ORD-3002", "Changed my mind", customer_confirmed=True, item_ids=[SIGNED_EDITION], today=TODAY
    )
    assert only_final["error_code"] == "final_sale"

    # Asking for the whole order together must not smuggle the final-sale item through.
    mixed = tools.create_return_refund(
        store, MAYA, "ORD-3002", "Changed my mind", customer_confirmed=True,
        item_ids=[WISE_MANS_FEAR, SIGNED_EDITION], today=TODAY,
    )
    assert mixed["error_code"] == "requested_item_ineligible"
    assert store.returns == []
    assert store.get_order("ORD-3002").status.value == "delivered"


def test_partial_return_of_eligible_item_refunds_exact_cents(store):
    result = tools.create_return_refund(
        store, MAYA, "ORD-3002", "Did not enjoy it", customer_confirmed=True, item_ids=["item-107"], today=TODAY
    )
    assert result["ok"] is True
    assert result["returned_item_ids"] == [WISE_MANS_FEAR]
    assert Decimal(str(result["refund_amount"])) == Decimal("28.00")  # not the 148.00 order total
    assert result["order_status"] == "partially_returned"
    assert store.returns[0].item_ids == [WISE_MANS_FEAR]
    assert Decimal(str(store.returns[0].refund_amount)) == Decimal("28.00")


def test_same_item_cannot_be_returned_twice(store):
    first = tools.create_return_refund(
        store, MAYA, "ORD-3002", "Did not enjoy it", customer_confirmed=True, item_ids=[WISE_MANS_FEAR], today=TODAY
    )
    assert first["ok"] is True

    again = tools.create_return_refund(
        store, MAYA, "ORD-3002", "Trying again", customer_confirmed=True, item_ids=[WISE_MANS_FEAR], today=TODAY
    )
    assert again["error_code"] == "already_returned"
    whole_order = tools.create_return_refund(store, MAYA, "ORD-3002", "Trying again", customer_confirmed=True, today=TODAY)
    assert whole_order["ok"] is False
    assert len(store.returns) == 1

    check = tools.check_return_eligibility(store, MAYA, "ORD-3002", today=TODAY)
    reasons = {i["item_id"]: i["reason_code"] for i in check["ineligible_items"]}
    assert reasons == {WISE_MANS_FEAR: "already_returned", SIGNED_EDITION: "final_sale"}


def test_guest_lookup_failures_are_indistinguishable(store):
    wrong_email = tools.lookup_guest_order(store, "ORD-2001", "sarah.chen@example.com")
    wrong_order = tools.lookup_guest_order(store, "ORD-9999", "david.park@example.com")
    blank = tools.lookup_guest_order(store, "ORD-2001", "")
    assert wrong_email == wrong_order == blank
    assert wrong_email["error_code"] == "order_verification_failed"
    assert "order" not in wrong_email and "Atomic Habits" not in str(wrong_email)


def test_escalation_for_customer_and_guest_respects_ownership(store):
    customer = tools.escalate_to_human(store, MAYA, "Disputes final-sale decision", order_id="ORD-3002", priority="high")
    assert customer["ok"] is True and customer["ticket_id"].startswith("ESC-") and customer["priority"] == "high"

    guest = tools.escalate_to_human(store, None, "Guest cannot sign in to reset password")
    assert guest["ok"] is True and guest["customer_id"] is None

    foreign = tools.escalate_to_human(store, SARAH, "Question about an order", order_id="ORD-2001")
    assert foreign["error_code"] == "order_not_found_for_customer"
    assert [e.customer_id for e in store.escalations] == [MAYA, None]


def test_reset_restores_seed_state_without_touching_disk(store):
    seed_before = hashlib.sha256(DEFAULT_SEED_PATH.read_bytes()).hexdigest()
    tools.create_return_refund(store, DAVID, "ORD-2001", "Wrong book", customer_confirmed=True, today=TODAY)
    tools.escalate_to_human(store, MAYA, "Needs help")
    generate_customer(store, client=FakeStructuredOutputClient(_generated_bundle()), today=TODAY, seed=1)
    assert store.returns and store.escalations and len(store.customers) == 4

    store.reset()
    assert store.returns == [] and store.escalations == []
    assert len(store.customers) == 3 and len(store.orders) == 5
    assert store.get_order("ORD-2001").status.value == "delivered"
    assert hashlib.sha256(DEFAULT_SEED_PATH.read_bytes()).hexdigest() == seed_before


def test_generated_customer_never_reuses_an_existing_name(store):
    # The fake model always answers "Maya Patel", imitating the real model's habit of repeating one name.
    maya = _generated_bundle()
    maya.customer.name, maya.customer.email = "Maya Patel", "maya.patel@example.com"
    requests: list[str] = []

    def parse(**kwargs):
        requests.append(kwargs["input"])
        return SimpleNamespace(output_parsed=maya.model_copy(deep=True), status="completed")

    client = SimpleNamespace(responses=SimpleNamespace(parse=parse))
    generated = [generate_customer(store, client=client, today=TODAY)["customer"] for _ in range(8)]

    names = ["Sarah Chen", "David Park", "Maya Patel"] + [c["name"] for c in generated]
    first_names = [n.split()[0].casefold() for n in names]
    assert len(set(first_names)) == len(first_names)
    for customer, request in zip(generated, requests, strict=True):
        # The model is told the exact unused identity Python picked, and the result keeps it.
        assert f'name "{customer["name"]}"' in request and customer["email"] in request
        assert customer["email"].startswith(customer["name"].lower().replace(" ", ".") + "@")
        assert customer["customer_id"] in store.customers
    assert len({c["customer_id"] for c in generated}) == 8

def test_generated_customer_is_normalized_and_final_sale_is_blocked(store):
    result = generate_customer(store, client=FakeStructuredOutputClient(_generated_bundle()), today=TODAY, seed=1)
    assert result["ok"] is True
    customer_id = result["customer"]["customer_id"]
    assert customer_id == "CUST-1004"

    orders = store.orders_for_customer(customer_id)
    assert len(orders) == 2 and all(o.order_id != "ORD-2001" for o in orders)
    signed = next(o for o in orders if o.items[0].format == BookFormat.SIGNED_COLLECTOR)
    assert signed.items[0].is_final_sale is True
    shipped = next(o for o in orders if o.status.value == "shipped")
    assert shipped.delivered_at is None and shipped.total == 29.0
    assert store.get_order("ORD-2001").customer_id == DAVID

    check = tools.check_return_eligibility(store, customer_id, signed.order_id, today=TODAY)
    assert check["eligible"] is False and check["reason_code"] == "final_sale"
