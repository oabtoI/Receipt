"""Mock order database. These are the only facts the rules engine trusts."""

import re
from dataclasses import dataclass
from datetime import date


@dataclass(frozen=True)  # like a Java record: fields can't change after creation
class Order:
    order_id: str
    email: str
    item: str
    price_cents: int  # whole cents, because floats can't store 0.10 exactly
    delivered_on: date | None  # None means not delivered yet
    final_sale: bool = False
    already_refunded: bool = False


# The mock store's "today". Fixed, so the sample orders below never go out of date.
DEMO_TODAY = date(2026, 12, 26)

_ORDERS = [
    Order("A1001", "maya@example.com", "Wool scarf", 3500, date(2026, 12, 16)),
    Order("A1002", "liam@example.com", "Desk lamp", 6000, date(2026, 11, 1)),
    Order("A1003", "sofia@example.com", "Clearance boots", 4500, date(2026, 12, 20), final_sale=True),
    Order("A1004", "noah@example.com", "Backpack", 8000, date(2026, 12, 10), already_refunded=True),
    Order("A1005", "zara@example.com", "Espresso machine", 34900, date(2026, 12, 18)),
    Order("A1006", "omar@example.com", "Headphones", 12000, None),
]

# What a complete order number and email look like. Used to spot incomplete requests.
ORDER_NUMBER = re.compile(r"\bA\d{4}\b", re.IGNORECASE)
EMAIL = re.compile(r"[^\s@]+@[^\s@]+\.\w+")

# A dict works like a Java HashMap: order_id -> Order. This never changes: each shop keeps its
# own list of what it has refunded (see shop.py).
ORDERS = {order.order_id: order for order in _ORDERS}


def is_complete(order_id: str | None, email: str | None) -> bool:
    """True if both details are whole. This says nothing about whether the order is real."""
    return bool(
        order_id and ORDER_NUMBER.fullmatch(order_id.strip())
        and email and EMAIL.fullmatch(email.strip())
    )


def is_wrong_format(order_id: str | None) -> bool:
    """True for a number no order can have, like "0976". Says nothing about real-looking ones."""
    return bool(order_id and order_id.strip() and not ORDER_NUMBER.fullmatch(order_id.strip()))


def find_order(order_id: str) -> Order | None:
    """Look up an order, ignoring spaces and upper/lower case in the number."""
    return ORDERS.get(order_id.strip().upper())
