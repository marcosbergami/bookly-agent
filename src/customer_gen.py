"""Random customer generator using Structured Outputs on the Responses API.

Generates one customer with 1 to 3 orders, normalizes the result in Python, and inserts it
into a BooklyStore. Run with python -m src.customer_gen (needs OPENAI_API_KEY).
"""

from __future__ import annotations

import random
import re
from datetime import date, timedelta
from decimal import Decimal
from typing import Any

from dotenv import load_dotenv

from src.config import resolve_model
from src.models import (
    BookItem,
    Customer,
    GeneratedCustomerBundle,
    Order,
    OrderStatus,
    money,
)
from src.store import BooklyStore

GENERATION_REASONING_EFFORT = "none"

SYSTEM_PROMPT = """You generate realistic but fictional test data for Bookly, an online bookstore.
Create exactly one customer and between 1 and 3 of their orders.

Rules:
- Use the customer name and email given in the request, exactly as written.
- Use real, well-known book titles with their real authors.
- Prices are in USD, typically between 8.00 and 45.00; signed collector editions can be 60.00 to 150.00.
- Order status is one of: processing, shipped, delivered.
- Dates must be ISO format YYYY-MM-DD and consistent with the status:
  - processing: not shipped; shipped_at, delivered_at, tracking_number and carrier are null.
  - shipped: shipped_at is set, delivered_at is null, estimated_delivery is a few days in the future.
  - delivered: shipped_at and delivered_at are set, delivered_at is on or before today.
- placed_at <= shipped_at <= delivered_at when those dates exist.
- Orders should be recent: placed within the last 60 days before today.
- Occasionally include a final-sale item (signed collector edition, e-book, audiobook, or gift card),
  occasionally put a final-sale item and a regular book in the same order,
  and occasionally include an order delivered more than 30 days ago.
- Mark is_final_sale true for every signed collector edition, e-book, audiobook, and gift card.
- Shipped and delivered orders have a carrier (UPS, USPS, or FedEx) and a tracking number.
"""

# Identity is picked in Python because the model keeps reusing the same few names (often "Maya").
# None of these overlap with the seeded customers.
FIRST_NAMES = (
    "Amara", "Andre", "Beatriz", "Caleb", "Camille", "Diego", "Elena", "Farah",
    "Gabriel", "Hana", "Isaac", "Jasmine", "Kenji", "Leila", "Lucas", "Mateo",
    "Nadia", "Naomi", "Omar", "Priya", "Rafael", "Sofia", "Theo", "Yara",
    "Zara", "Marcus", "Ingrid", "Tomas", "Aisha", "Felix",
)
LAST_NAMES = (
    "Alvarez", "Bennett", "Castillo", "Dubois", "Eriksson", "Fischer", "Garcia", "Haddad",
    "Ibrahim", "Jensen", "Kim", "Lopez", "Mensah", "Nakamura", "Okafor", "Petrov",
    "Quintero", "Rossi", "Silva", "Tanaka", "Ueda", "Vargas", "Walsh", "Xu",
    "Yamamoto", "Nguyen", "Kowalski", "Osei", "Moreau", "Reyes",
)
EMAIL_DOMAINS = ("example.com", "example.net", "example.org")

ARCHETYPES = (
    ("science fiction and fantasy", "Include a signed collector edition of a fantasy novel."),
    ("culinary and baking", "Make the customer have one delivered order of cookbooks."),
    ("modern history", "Include an order delivered more than 30 days ago."),
    ("mystery and thriller", "Make the customer have two recent orders with different statuses."),
    ("architecture and design", "Include a large-format hardcover art or design book."),
    ("literary fiction", "Make the customer have three orders."),
    ("nature and travel", "Make the customer have one order that is still processing."),
    ("biographies and memoirs", "Include an audiobook or e-book alongside a paperback."),
    ("graphic novels", "Make the customer have two orders, one shipped and one delivered."),
    ("philosophy and essays", "Include a gift card or other final-sale item in one order."),
)


def _name_tokens(name: str) -> set[str]:
    """Case-insensitive full name plus first name, used to detect collisions."""
    cleaned = " ".join(name.split()).casefold()
    return {cleaned, cleaned.split(" ")[0]} if cleaned else set()


def _pick_identity(store: BooklyStore, rng: random.Random) -> tuple[str, str, tuple[str, str]]:
    """Random full name unused by any existing customer, with a matching email and an archetype.

    A name is rejected if its first name or full name matches an existing customer, case-insensitively.
    """
    taken: set[str] = set()
    for customer in store.customers.values():
        taken |= _name_tokens(customer.name)

    firsts = [f for f in FIRST_NAMES if f.casefold() not in taken] or list(FIRST_NAMES)
    pool = [
        f"{first} {last}"
        for first in firsts
        for last in LAST_NAMES
        if f"{first} {last}".casefold() not in taken
    ]
    name = rng.choice(pool)
    email = name.lower().replace(" ", ".") + "@" + rng.choice(EMAIL_DOMAINS)
    return name, email, rng.choice(ARCHETYPES)


def _call_structured_outputs(
    client: Any, model: str, today: date, name: str, email: str, archetype: tuple[str, str]
) -> GeneratedCustomerBundle:
    """Ask the model for orders for the customer Python already picked, via Structured Outputs."""
    genre, hint = archetype
    response = client.responses.parse(
        model=model,
        instructions=SYSTEM_PROMPT,
        input=(
            f"Today is {today.isoformat()}. "
            f"The customer is exactly: name \"{name}\", email \"{email}\". Use this name and email as given. "
            f"Their orders should mostly be {genre} books. {hint}"
        ),
        text_format=GeneratedCustomerBundle,
        reasoning={"effort": GENERATION_REASONING_EFFORT},
    )
    parsed = response.output_parsed
    if parsed is None:
        raise ValueError(
            f"The model did not return a parsed customer bundle (status: {getattr(response, 'status', 'unknown')})."
        )
    return parsed


CUSTOMER_ID_PATTERN = r"CUST-(\d+)"


def _next_number(ids: Any, pattern: str, floor: int) -> int:
    numbers = [int(m.group(1)) for value in ids if (m := re.fullmatch(pattern, value))]
    return max([floor, *numbers]) + 1


def _next_customer_id(store: BooklyStore) -> str:
    """One more than the highest existing CUST number, so ids never collide and carry no PII."""
    return f"CUST-{_next_number(store.customers, CUSTOMER_ID_PATTERN, 1000)}"


def _tracking_number(carrier: str, rng: random.Random) -> str:
    if carrier == "USPS":
        return "9405" + "".join(str(rng.randint(0, 9)) for _ in range(18))
    if carrier == "FedEx":
        return "".join(str(rng.randint(0, 9)) for _ in range(12))
    return "1Z" + "".join(rng.choice("0123456789ABCDEFGHJKLMNPQRSTUVWXYZ") for _ in range(16))


def normalize_bundle(
    bundle: GeneratedCustomerBundle,
    store: BooklyStore,
    today: date | None = None,
    rng: random.Random | None = None,
    identity: tuple[str, str] | None = None,
) -> tuple[Customer, list[Order]]:
    """Turn raw model output into validated Customer and Order objects.

    The model is not trusted with ids, totals, statuses, final-sale flags, or (when identity is
    given) the name and email. Ids are reassigned, totals recomputed, statuses limited to
    processing, shipped, or delivered, and dates made consistent with the status.
    """
    today = today or date.today()
    rng = rng or random.Random()

    customer_id = _next_customer_id(store)
    customer = Customer(
        customer_id=customer_id,
        name=(identity[0] if identity else bundle.customer.name).strip(),
        email=(identity[1] if identity else bundle.customer.email).strip().lower(),
    )

    raw_orders = bundle.orders[:3]
    if not raw_orders:
        raise ValueError("The generated customer has no orders.")

    next_order = _next_number(store.orders, r"ORD-(\d+)", 9000)
    next_item = _next_number(store.all_item_ids(), r"ITEM-(\d+)", 100)
    orders: list[Order] = []

    for raw in raw_orders:
        items: list[BookItem] = []
        for item in raw.items:
            items.append(
                BookItem(
                    item_id=f"ITEM-{next_item}",
                    sku=item.sku.strip() or f"BK-GEN-{rng.randint(1000, 9999)}",
                    title=item.title.strip(),
                    author=item.author.strip() or None,
                    format=item.format,
                    unit_price=money(max(0.0, item.unit_price)),
                    quantity=max(1, item.quantity),
                    is_final_sale=item.is_final_sale,
                )
            )
            next_item += 1
        if not items:
            continue

        # A brand-new generated order cannot already be returned, partially returned, or cancelled.
        status = raw.status
        if status in (OrderStatus.RETURNED, OrderStatus.PARTIALLY_RETURNED):
            status = OrderStatus.DELIVERED

        placed = min(raw.placed_at, today)
        shipped = raw.shipped_at
        delivered = raw.delivered_at
        estimated = raw.estimated_delivery
        carrier = (raw.carrier or "").strip() or None
        tracking = (raw.tracking_number or "").strip() or None

        if status in (OrderStatus.SHIPPED, OrderStatus.DELIVERED):
            shipped = max(shipped or placed + timedelta(days=1), placed)
            carrier = carrier if carrier in {"UPS", "USPS", "FedEx"} else "UPS"
            tracking = tracking or _tracking_number(carrier, rng)
        else:
            status = OrderStatus.PROCESSING
            shipped = None
            carrier = None
            tracking = None

        if status == OrderStatus.DELIVERED:
            delivered = delivered or shipped + timedelta(days=3)
            delivered = min(max(delivered, shipped), today)
            estimated = estimated or delivered
        else:
            delivered = None
            if status == OrderStatus.SHIPPED:
                estimated = estimated or shipped + timedelta(days=4)

        orders.append(
            Order(
                order_id=f"ORD-{next_order}",
                customer_id=customer_id,
                status=status,
                placed_at=placed,
                shipped_at=shipped,
                delivered_at=delivered,
                estimated_delivery=estimated,
                shipping_method=raw.shipping_method,
                carrier=carrier,
                tracking_number=tracking,
                items=items,
                total=money(sum(Decimal(str(it.line_total)) for it in items)),
            )
        )
        next_order += 1

    if not orders:
        raise ValueError("The generated customer has no orders with items.")
    return customer, orders


def generate_customer(
    store: BooklyStore,
    client: Any | None = None,
    model: str | None = None,
    today: date | None = None,
    seed: int | None = None,
    insert: bool = True,
) -> dict[str, Any]:
    """Generate a customer with Structured Outputs and add it to the store (insert=False only validates).

    Name, email, and archetype are picked in Python and enforced on the result, because the model
    keeps reusing the same names. seed makes that Python-side randomness repeatable.
    """
    load_dotenv()
    today = today or date.today()
    rng = random.Random(seed)

    if client is None:
        from openai import OpenAI  # lazy, so importing this module needs no key

        client = OpenAI()

    name, email, archetype = _pick_identity(store, rng)
    bundle = _call_structured_outputs(client, resolve_model(model), today, name, email, archetype)
    customer, orders = normalize_bundle(bundle, store, today=today, rng=rng, identity=(name, email))
    if insert:
        store.add_customer_with_orders(customer, orders)

    return {
        "ok": True,
        "inserted": insert,
        "customer": customer.model_dump(mode="json"),
        "orders": [o.model_dump(mode="json") for o in orders],
    }


if __name__ == "__main__":
    import json

    demo_store = BooklyStore()
    print(json.dumps(generate_customer(demo_store), indent=2))
