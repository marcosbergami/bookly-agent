"""In-memory store seeded from data/seed_data.json. Changes never touch the seed file.

Reads return deep copies and writes store deep copies, so callers cannot change store
state by mutating what they hold. Orders change only through set_order_status().
"""

from __future__ import annotations

import copy
import json
from datetime import date, timedelta
from pathlib import Path

from src.models import Customer, EscalationRecord, Order, OrderStatus, ReturnRecord

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SEED_PATH = PROJECT_ROOT / "data" / "seed_data.json"
ORDER_DATE_FIELDS = ("placed_at", "shipped_at", "delivered_at", "estimated_delivery")


def _normalize_id(value: str | None) -> str:
    return value.strip().upper() if isinstance(value, str) else ""


def _shift_order_dates(seed: dict, today: date) -> None:
    """Move every order date so the seed's anchor_date lands on today.

    The seed file is written as if today were its anchor_date. Shifting by the same number of
    days keeps each order's age, so an order delivered 5 days before the anchor is always 5 days
    old, and a shipped order's estimated delivery stays in the future.
    """
    anchor = seed.get("anchor_date")
    if not anchor:
        return
    delta = today - date.fromisoformat(anchor)
    for order in seed.get("orders", []):
        for field in ORDER_DATE_FIELDS:
            if order.get(field):
                order[field] = (date.fromisoformat(order[field]) + delta).isoformat()


class BooklyStore:
    """today is the day the seed is lined up with (default: the real date when the store is built)."""

    def __init__(self, seed_path: str | Path | None = None, data: dict | None = None, today: date | None = None):
        self.today = today or date.today()
        if data is not None:
            self._seed = copy.deepcopy(data)
        else:
            with open(Path(seed_path) if seed_path else DEFAULT_SEED_PATH, encoding="utf-8") as f:
                self._seed = json.load(f)
        self._load_from_seed()

    def _load_from_seed(self) -> None:
        seed = copy.deepcopy(self._seed)
        _shift_order_dates(seed, self.today)
        self._customers: dict[str, Customer] = {}
        for c in seed.get("customers", []):
            customer = Customer.model_validate(c)
            key = _normalize_id(customer.customer_id)
            if key in self._customers:
                raise ValueError(f"Duplicate customer_id {customer.customer_id}.")
            self._customers[key] = customer
        self._orders: dict[str, Order] = {}
        for o in seed.get("orders", []):
            order = Order.model_validate(o)
            key = _normalize_id(order.order_id)
            if key in self._orders:
                raise ValueError(f"Duplicate order_id {order.order_id}.")
            if _normalize_id(order.customer_id) not in self._customers:
                raise ValueError(f"Order {order.order_id} references unknown customer {order.customer_id}.")
            self._orders[key] = order
        self._validate_unique_item_ids()
        self._returns: list[ReturnRecord] = [
            ReturnRecord.model_validate(r) for r in seed.get("returns", [])
        ]
        self._escalations: list[EscalationRecord] = [
            EscalationRecord.model_validate(e) for e in seed.get("escalations", [])
        ]

    def _validate_unique_item_ids(self) -> None:
        seen: set[str] = set()
        for order in self._orders.values():
            for item in order.items:
                key = item.item_id.upper()
                if key in seen:
                    raise ValueError(f"Duplicate item_id {item.item_id} in {order.order_id}.")
                seen.add(key)

    def reset(self) -> None:
        self._load_from_seed()

    @property
    def customers(self) -> dict[str, Customer]:
        return copy.deepcopy(self._customers)

    @property
    def orders(self) -> dict[str, Order]:
        return copy.deepcopy(self._orders)

    @property
    def returns(self) -> list[ReturnRecord]:
        return copy.deepcopy(self._returns)

    @property
    def escalations(self) -> list[EscalationRecord]:
        return copy.deepcopy(self._escalations)

    def get_customer(self, customer_id: str | None) -> Customer | None:
        key = _normalize_id(customer_id)
        customer = self._customers.get(key) if key else None
        return customer.model_copy(deep=True) if customer else None

    def get_order(self, order_id: str | None) -> Order | None:
        key = _normalize_id(order_id)
        order = self._orders.get(key) if key else None
        return order.model_copy(deep=True) if order else None

    def orders_for_customer(self, customer_id: str) -> list[Order]:
        key = _normalize_id(customer_id)
        orders = [o for o in self._orders.values() if _normalize_id(o.customer_id) == key]
        orders.sort(key=lambda o: (o.placed_at, o.order_id), reverse=True)
        return copy.deepcopy(orders)

    def returns_for_order(self, order_id: str) -> list[ReturnRecord]:
        key = _normalize_id(order_id)
        return [r.model_copy(deep=True) for r in self._returns if _normalize_id(r.order_id) == key]

    def returned_item_ids(self, order_id: str) -> set[str]:
        """item_ids already returned for this order, across all partial returns."""
        return {item_id.upper() for r in self.returns_for_order(order_id) for item_id in r.item_ids}

    def all_item_ids(self) -> set[str]:
        return {item.item_id for order in self._orders.values() for item in order.items}

    def add_customer_with_orders(self, customer: Customer, orders: list[Order]) -> None:
        customer_key = _normalize_id(customer.customer_id)
        if customer_key in self._customers:
            raise ValueError(f"Customer {customer.customer_id} already exists.")
        existing_items = {i.upper() for i in self.all_item_ids()}
        new_orders: dict[str, Order] = {}
        new_items: set[str] = set()
        for order in orders:
            order_key = _normalize_id(order.order_id)
            if order_key in self._orders or order_key in new_orders:
                raise ValueError(f"Order {order.order_id} already exists.")
            if _normalize_id(order.customer_id) != customer_key:
                raise ValueError(
                    f"Order {order.order_id} belongs to {order.customer_id}, not {customer.customer_id}."
                )
            for item in order.items:
                key = item.item_id.upper()
                if key in existing_items or key in new_items:
                    raise ValueError(f"item_id already in use: {item.item_id}.")
                new_items.add(key)
            new_orders[order_key] = order.model_copy(deep=True)
        self._customers[customer_key] = customer.model_copy(deep=True)
        self._orders.update(new_orders)

    def set_order_status(self, order_id: str, status: OrderStatus) -> None:
        key = _normalize_id(order_id)
        if key not in self._orders:
            raise KeyError(f"Order {order_id} not found.")
        self._orders[key].status = OrderStatus(status)

    def add_return(self, record: ReturnRecord) -> None:
        self._returns.append(record.model_copy(deep=True))

    def add_escalation(self, record: EscalationRecord) -> None:
        self._escalations.append(record.model_copy(deep=True))

    def next_return_id(self) -> str:
        numbers = [int(r.return_id[4:]) for r in self._returns if r.return_id[4:].isdigit()]
        return f"RET-{max([5000, *numbers]) + 1}"

    def next_ticket_id(self) -> str:
        numbers = [int(e.ticket_id[4:]) for e in self._escalations if e.ticket_id[4:].isdigit()]
        return f"ESC-{max([7000, *numbers]) + 1}"
