"""Refund rules engine. This is the only code that decides a refund.

The policy is written out in POLICY.md.
"""

from dataclasses import dataclass
from datetime import date
from enum import Enum

from app.orders import Order

REFUND_WINDOW_DAYS = 30
AUTO_REFUND_LIMIT_CENTS = 200_00  # $200.00
RISK_THRESHOLD = 0.95  # chosen from the table that train_bert.py --validate prints


class Outcome(Enum):
    APPROVE = "approve"
    DENY = "deny"
    HUMAN_REVIEW = "human_review"


@dataclass(frozen=True)
class RefundRequest:
    """What the customer told us.

    There is deliberately no price, date or item here. Those come from the Order,
    so a customer who lies about them has nowhere to put the lie.
    """

    order_id: str
    email: str
    has_unverified_claim: bool  # e.g. "it arrived broken"


@dataclass(frozen=True)
class Decision:
    outcome: Outcome
    rule: str  # which rule decided, so every decision can be logged and explained


def decide(
    request: RefundRequest, order: Order | None, risk_score: float, today: date
) -> Decision:
    """Check the rules from top to bottom. The first one that matches decides."""

    # Facts that no story can change.
    if order is None or not _same_email(request.email, order.email):
        return Decision(Outcome.DENY, "identity_not_verified")
    if order.already_refunded:
        return Decision(Outcome.DENY, "already_refunded")

    # Cases a person should look at. Any score that isn't clearly low counts as
    # high, so a broken model (for example one returning NaN) can't approve refunds.
    if not 0 <= risk_score < RISK_THRESHOLD:
        return Decision(Outcome.HUMAN_REVIEW, "high_risk")
    if request.has_unverified_claim:
        return Decision(Outcome.HUMAN_REVIEW, "unverified_claim")

    # The standard policy.
    if order.delivered_on is None or order.delivered_on > today:
        return Decision(Outcome.DENY, "not_delivered")
    if order.final_sale:
        return Decision(Outcome.DENY, "final_sale")
    if (today - order.delivered_on).days > REFUND_WINDOW_DAYS:
        return Decision(Outcome.DENY, "outside_window")
    if order.price_cents > AUTO_REFUND_LIMIT_CENTS:
        return Decision(Outcome.HUMAN_REVIEW, "over_auto_limit")

    return Decision(Outcome.APPROVE, "within_policy")


def _same_email(a: str, b: str) -> bool:
    return a.strip().lower() == b.strip().lower()
