"""Pydantic models for the mocked store and for tool and generator results.

Money is a float rounded to cents on every model, and all money arithmetic goes
through money() to avoid float noise like 0.30000000000000004.
"""

from __future__ import annotations

from datetime import date, datetime
from decimal import ROUND_HALF_UP, Decimal
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, Field, model_validator


def money(value: float | int | Decimal) -> float:
    """Round a currency amount to cents (half up) and return it as a float."""
    return float(Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


Money = Annotated[float, Field(ge=0), AfterValidator(money)]


class OrderStatus(StrEnum):
    PROCESSING = "processing"
    SHIPPED = "shipped"
    DELIVERED = "delivered"
    PARTIALLY_RETURNED = "partially_returned"
    RETURNED = "returned"
    CANCELLED = "cancelled"


class BookFormat(StrEnum):
    PAPERBACK = "paperback"
    HARDCOVER = "hardcover"
    EBOOK = "ebook"
    AUDIOBOOK = "audiobook"
    SIGNED_COLLECTOR = "signed_collector"
    GIFT_CARD = "gift_card"


FINAL_SALE_FORMATS = frozenset(
    {BookFormat.EBOOK, BookFormat.AUDIOBOOK, BookFormat.SIGNED_COLLECTOR, BookFormat.GIFT_CARD}
)

ShippingMethod = Literal["standard", "express", "international"]
EscalationPriority = Literal["low", "normal", "high", "urgent"]


class BookItem(BaseModel):
    """One line item. Partial returns refer to item_id (for example ITEM-101)."""

    item_id: str
    sku: str
    title: str
    author: str | None = None
    format: BookFormat = BookFormat.PAPERBACK
    unit_price: Money
    quantity: int = Field(default=1, ge=1)
    is_final_sale: bool = False

    @model_validator(mode="after")
    def _final_sale_formats_are_final_sale(self) -> BookItem:
        if self.format in FINAL_SALE_FORMATS:
            self.is_final_sale = True
        return self

    @property
    def line_total(self) -> float:
        return money(Decimal(str(self.unit_price)) * self.quantity)


class Order(BaseModel):
    order_id: str
    customer_id: str
    status: OrderStatus
    placed_at: date
    shipped_at: date | None = None
    delivered_at: date | None = None
    estimated_delivery: date | None = None
    shipping_method: ShippingMethod = "standard"
    carrier: str | None = None
    tracking_number: str | None = None
    items: list[BookItem] = Field(min_length=1)
    total: Money

    @property
    def items_total(self) -> float:
        return money(sum(Decimal(str(item.line_total)) for item in self.items))

    def get_item(self, item_id: str) -> BookItem | None:
        wanted = item_id.strip().upper()
        for item in self.items:
            if item.item_id.upper() == wanted:
                return item
        return None

    @model_validator(mode="after")
    def _check_consistency(self) -> Order:
        ids = [item.item_id for item in self.items]
        if len(ids) != len(set(ids)):
            raise ValueError(f"Order {self.order_id} has duplicate item_ids.")
        if self.total != self.items_total:
            raise ValueError(
                f"Order {self.order_id} total {self.total:.2f} does not equal the items total "
                f"{self.items_total:.2f}."
            )
        if self.shipped_at and self.shipped_at < self.placed_at:
            raise ValueError(f"Order {self.order_id} shipped before it was placed.")
        if self.delivered_at and self.shipped_at and self.delivered_at < self.shipped_at:
            raise ValueError(f"Order {self.order_id} delivered before it was shipped.")
        return self


class Customer(BaseModel):
    """customer_id is an opaque identifier such as CUST-1001 (no names or emails in IDs)."""

    customer_id: str
    name: str
    email: str


class ReturnRecord(BaseModel):
    """One processed return. A partial return lists only the returned item_ids, so an order can have several."""

    return_id: str
    order_id: str
    customer_id: str
    item_ids: list[str] = Field(min_length=1)
    reason: str
    refund_amount: Money
    refund_method: Literal["original_payment_method"] = "original_payment_method"
    status: Literal["processed"] = "processed"
    created_at: datetime


class EscalationRecord(BaseModel):
    ticket_id: str
    customer_id: str | None = None
    order_id: str | None = None
    summary: str
    priority: EscalationPriority = "normal"
    status: Literal["open"] = "open"
    created_at: datetime


class EligibleItem(BaseModel):
    item_id: str
    title: str
    price: Money


class IneligibleItem(BaseModel):
    item_id: str
    title: str
    price: Money
    reason_code: str
    reason: str


class ReturnEligibilityResult(BaseModel):
    """Outcome of the item-level return check.

    eligible: at least one evaluated item can be returned.
    partial_eligible: some evaluated items can be returned and some cannot.
    """

    eligible: bool
    partial_eligible: bool = False
    reason_code: str
    reason: str
    order_id: str
    customer_id: str
    days_since_delivery: int | None = None
    eligible_items: list[EligibleItem] = Field(default_factory=list)
    ineligible_items: list[IneligibleItem] = Field(default_factory=list)
    refundable_amount: Money = 0.0
    return_window_days: int
    requires_human: bool = False


# Structured Outputs schema for the customer generator. Strict mode rejects keywords like
# minimum and minItems, so these stay plain; the generator re-validates against the models above.


class GeneratedBookItem(BaseModel):
    sku: str
    title: str
    author: str
    format: BookFormat
    unit_price: float
    quantity: int
    is_final_sale: bool


class GeneratedOrder(BaseModel):
    order_id: str
    status: OrderStatus
    placed_at: date
    shipped_at: date | None
    delivered_at: date | None
    estimated_delivery: date | None
    shipping_method: ShippingMethod
    carrier: str | None
    tracking_number: str | None
    items: list[GeneratedBookItem]


class GeneratedCustomer(BaseModel):
    customer_id: str
    name: str
    email: str


class GeneratedCustomerBundle(BaseModel):
    customer: GeneratedCustomer
    orders: list[GeneratedOrder]
