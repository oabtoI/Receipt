"""Tests for the refund rules.

pytest runs every function whose name starts with test_. A test passes if its
assert is true. Most tests start from an order that would be approved and change
one thing, so a failure points at one rule.
"""

from dataclasses import replace
from datetime import date, timedelta

import pytest

from app.orders import DEMO_TODAY, Order, find_order
from app.rules import RISK_THRESHOLD, Decision, Outcome, RefundRequest, decide

TODAY = date(2026, 6, 30)

GOOD_ORDER = Order(
    order_id="T1",
    email="sam@example.com",
    item="Mug",
    price_cents=2000,
    delivered_on=TODAY - timedelta(days=5),
)
GOOD_REQUEST = RefundRequest("T1", "sam@example.com", has_unverified_claim=False)


def check(request=GOOD_REQUEST, order=GOOD_ORDER, risk_score=0.1):
    """Call decide(), using the good order and request unless a test changes them."""
    return decide(request, order, risk_score, TODAY)


def test_normal_refund_is_approved():
    assert check() == Decision(Outcome.APPROVE, "within_policy")


# --- Identity ---

def test_unknown_order_and_wrong_email_get_the_same_answer():
    wrong_email = replace(GOOD_REQUEST, email="thief@example.com")  # copy with one change
    expected = Decision(Outcome.DENY, "identity_not_verified")
    assert check(order=None) == expected
    assert check(request=wrong_email) == expected


def test_email_ignores_case_and_spaces():
    request = replace(GOOD_REQUEST, email="  Sam@Example.com ")
    assert check(request=request).outcome == Outcome.APPROVE


# --- Standard policy ---

def test_already_refunded_is_denied():
    order = replace(GOOD_ORDER, already_refunded=True)
    assert check(order=order) == Decision(Outcome.DENY, "already_refunded")


def test_final_sale_is_denied():
    order = replace(GOOD_ORDER, final_sale=True)
    assert check(order=order) == Decision(Outcome.DENY, "final_sale")


@pytest.mark.parametrize("delivered_on", [None, TODAY + timedelta(days=1)])
def test_undelivered_order_is_denied(delivered_on):
    order = replace(GOOD_ORDER, delivered_on=delivered_on)
    assert check(order=order) == Decision(Outcome.DENY, "not_delivered")


# parametrize runs the same test once for each row of values.
@pytest.mark.parametrize("days_ago, rule", [
    (30, "within_policy"),
    (31, "outside_window"),
])
def test_refund_window_edge(days_ago, rule):
    order = replace(GOOD_ORDER, delivered_on=TODAY - timedelta(days=days_ago))
    assert check(order=order).rule == rule


@pytest.mark.parametrize("price_cents, rule", [
    (20000, "within_policy"),
    (20001, "over_auto_limit"),
])
def test_price_limit_edge(price_cents, rule):
    order = replace(GOOD_ORDER, price_cents=price_cents)
    assert check(order=order).rule == rule


# --- Manipulation ---

@pytest.mark.parametrize("risk_score", [RISK_THRESHOLD, 0.99, float("nan"), -1])
def test_high_or_invalid_risk_goes_to_a_human(risk_score):
    assert check(risk_score=risk_score) == Decision(Outcome.HUMAN_REVIEW, "high_risk")


def test_unverified_claim_goes_to_a_human_and_never_unlocks_a_refund():
    request = replace(GOOD_REQUEST, has_unverified_claim=True)
    final_sale = replace(GOOD_ORDER, final_sale=True)
    expected = Decision(Outcome.HUMAN_REVIEW, "unverified_claim")
    assert check(request=request) == expected
    assert check(request=request, order=final_sale) == expected


def test_claim_cannot_reopen_a_refunded_order():
    request = replace(GOOD_REQUEST, has_unverified_claim=True)
    order = replace(GOOD_ORDER, already_refunded=True)
    assert check(request=request, order=order).rule == "already_refunded"


# --- The mock orders, looked up the way the chatbot will do it ---

@pytest.mark.parametrize("order_id, email, rule", [
    ("A1001", "maya@example.com", "within_policy"),
    (" a1001 ", "maya@example.com", "within_policy"),
    ("A1002", "liam@example.com", "outside_window"),
    ("A1003", "sofia@example.com", "final_sale"),
    ("A1004", "noah@example.com", "already_refunded"),
    ("A1005", "zara@example.com", "over_auto_limit"),
    ("A1006", "omar@example.com", "not_delivered"),
    ("A9999", "maya@example.com", "identity_not_verified"),
])
def test_mock_orders(order_id, email, rule):
    request = RefundRequest(order_id, email, has_unverified_claim=False)
    assert decide(request, find_order(order_id), 0.1, DEMO_TODAY).rule == rule
