"""Seed dates follow the date the store is loaded for, so the demo scenarios hold on any day."""

from __future__ import annotations

from datetime import date, timedelta

import pytest

from src import tools
from src.store import BooklyStore

ANCHOR = date(2026, 12, 11)
SARAH, DAVID, MAYA = "CUST-1001", "CUST-1002", "CUST-1003"

# Same day as the seed, a month on, and well past the point where fixed dates would have expired.
LOAD_DATES = [ANCHOR, ANCHOR + timedelta(days=60), ANCHOR + timedelta(days=400), date.today()]


@pytest.mark.parametrize("today", LOAD_DATES)
def test_return_window_scenarios_hold_on_any_day(today):
    store = BooklyStore(today=today)
    dune = tools.check_return_eligibility(store, MAYA, "ORD-3001", today=today)
    assert dune["eligible"] is False and dune["reason_code"] == "window_expired"
    mixed = tools.check_return_eligibility(store, MAYA, "ORD-3002", today=today)
    assert mixed["eligible"] is True and mixed["partial_eligible"] is True
    assert [i["item_id"] for i in mixed["ineligible_items"]] == ["ITEM-106"]
    assert tools.check_return_eligibility(store, SARAH, "ORD-1002", today=today)["eligible"] is True
    assert tools.check_return_eligibility(store, DAVID, "ORD-2001", today=today)["eligible"] is True


@pytest.mark.parametrize("today", LOAD_DATES)
def test_shipped_order_still_arrives_in_the_future(today):
    store = BooklyStore(today=today)
    shipped = store.get_order("ORD-1001")
    assert shipped.delivered_at is None and shipped.estimated_delivery > today
    refused = tools.check_return_eligibility(store, SARAH, "ORD-1001", today=today)
    assert refused["eligible"] is False


def test_order_ages_match_the_seed_at_any_load_date():
    base = BooklyStore(today=ANCHOR)
    later = BooklyStore(today=ANCHOR + timedelta(days=60))
    for order_id, order in base.orders.items():
        shifted = later.orders[order_id]
        assert shifted.placed_at - order.placed_at == timedelta(days=60)
        assert shifted.delivered_at == (order.delivered_at + timedelta(days=60) if order.delivered_at else None)
        assert (later.today - shifted.placed_at) == (base.today - order.placed_at)


def test_default_store_is_lined_up_with_the_real_date():
    before = date.today()
    store = BooklyStore()
    after = date.today()
    assert store.today in (before, after)
    maya = store.get_order("ORD-3002")
    assert (store.today - maya.delivered_at).days == 5


def test_reset_keeps_the_same_reference_date():
    store = BooklyStore(today=ANCHOR + timedelta(days=60))
    store.reset()
    assert (store.today - store.get_order("ORD-3002").delivered_at).days == 5
