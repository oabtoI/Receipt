"""Tests for the store page: what it lists, and what staff can and can't do."""

import inspect
import re

import fakeredis
import pytest
from fastapi.testclient import TestClient

from app import main, rules, store
from app.shop import LocalShop, OnlineShop

client = TestClient(main.app)

LAMP = {"order_id": "A1002", "item": "Desk lamp", "price_cents": 6000,
        "delivered_on": "2026-11-01", "final_sale": False, "already_refunded": False}


@pytest.fixture(params=["local", "online"], autouse=True)  # runs every test with both kinds of shop
def shop(request, tmp_path):
    if request.param == "local":
        shop = LocalShop(tmp_path)
    else:
        shop = OnlineShop(fakeredis.FakeRedis(decode_responses=True), "visitor-1")
    main.app.dependency_overrides[main.get_shop] = lambda: shop
    yield shop
    main.app.dependency_overrides.clear()


@pytest.fixture
def log(shop):
    return lambda id, **changes: add_message(shop, id, **changes)


def add_message(shop, id, **changes):
    """Add one line to the message log: by default, a lamp request that needs a person."""
    entry = {
        "id": id, "time": "2026-12-26T14:05:00+00:00", "conversation_id": "1",
        "message": "It arrived cracked", "risk_score": 0.06, "decision": "human_review",
        "rule": "unverified_claim", "order": LAMP,
        "llm_answer": {"order_id": "a1002", "email": "liam@example.com"},
    } | changes
    shop.add_line("messages", {k: v for k, v in entry.items() if v is not ...})


def act(id, action):
    return client.post(f"/store/requests/{id}", json={"action": action})


def requests():
    return client.get("/store/requests").json()["requests"]


def test_rules_are_listed_in_the_order_they_are_checked():
    checked = re.findall(r'Decision\(Outcome\.\w+, "(\w+)"\)', inspect.getsource(rules.decide))
    assert list(store.RULES) == checked


def test_empty_log_gives_an_empty_list():
    assert requests() == []


def test_newest_request_is_first_with_the_whole_conversation(log):
    log("a", message="Hello", decision=...)  # ... leaves the field out
    log("b", message="It arrived cracked")
    log("c", message="Refund please", conversation_id="2")
    assert [r["id"] for r in requests()] == ["c", "b"]
    assert requests()[1]["messages"] == ["Hello", "It arrived cracked"]
    assert requests()[1]["order_id"] == "A1002"


def test_failed_messages_and_lines_without_an_id_are_skipped(log):
    log("a", error="TimeoutError: no answer", decision=...)
    log(...)
    assert requests() == []


def test_unknown_order_and_broken_score_can_be_shown(log):
    log("a", order=None, rule="identity_not_verified", decision="deny", risk_score=float("nan"))
    assert (requests()[0]["order"], requests()[0]["risk_score"]) == (None, None)


def test_staff_approval_refunds_the_order_once(log, shop):
    log("a")
    log("b", conversation_id="2")
    assert act("a", "approve").status_code == 200
    assert shop.find_order("A1002").already_refunded
    assert requests()[1]["staff_decision"] == "approve"
    assert requests()[1]["decision"] == "human_review"  # the bot's own decision stays
    assert act("b", "approve").json()["detail"] == "This order has already been refunded."
    assert act("b", "deny").status_code == 200


def test_staff_denial_does_not_refund(log, shop):
    log("a")
    act("a", "deny")
    assert not shop.find_order("A1002").already_refunded
    assert act("a", "approve").status_code == 409  # already decided


def test_staff_cannot_decide_what_the_rules_already_decided(log, shop):
    log("a", decision="deny", rule="outside_window")
    assert act("a", "approve").status_code == 409
    assert not shop.find_order("A1002").already_refunded


def test_flag_can_be_undone(log):
    log("a")
    act("a", "flag")
    assert requests()[0]["flagged"] is True
    act("a", "unflag")
    assert requests()[0]["flagged"] is False


def test_unknown_request_or_action_is_rejected():
    assert act("nope", "approve").status_code == 409
    assert act("nope", "delete").status_code == 422
