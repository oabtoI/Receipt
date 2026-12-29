"""Tests for the online demo: separate visitors, and limits on messages. Uses a fake Redis."""

import fakeredis
import pytest
from fastapi.testclient import TestClient

from app import limits, llm, main, risk
from app.llm import LLMAnswer, LLMResult

SCARF = {"conversation_id": "1", "message": "Refund A1001, maya@example.com"}


@pytest.fixture(autouse=True)
def database(monkeypatch):
    database = fakeredis.FakeRedis(decode_responses=True)
    monkeypatch.setattr(main, "database", database)
    monkeypatch.setattr(risk, "score_risk", lambda text: 0.1)
    answer = LLMAnswer(intent="refund", order_id="A1001", email="maya@example.com",
                       has_unverified_claim=False, draft="Thanks for getting in touch.")
    monkeypatch.setattr(llm, "analyze", lambda conversation: LLMResult(answer, 1000, 100))
    return database


def visitor():
    # https, because the cookie is only sent over a secure connection.
    return TestClient(main.app, base_url="https://testserver")


def chat(client, address="1.1.1.1", country="US"):
    headers = {"x-real-ip": address, "x-vercel-ip-country": country}
    return client.post("/chat", json=SCARF, headers=headers).json()


def test_visitors_have_separate_orders_and_requests():
    maya, stranger = visitor(), visitor()
    assert chat(maya)["outcome"] == "approve"
    assert chat(maya)["outcome"] == "deny"  # already refunded in this shop
    assert len(maya.get("/store/requests").json()["requests"]) == 2
    assert stranger.get("/store/requests").json()["requests"] == []
    assert not stranger.get("/demo/orders").json()["orders"][0]["already_refunded"]
    assert chat(stranger)["outcome"] == "approve"  # even with the same conversation id


def test_strangers_cannot_act_on_each_others_requests():
    maya, stranger = visitor(), visitor()
    chat(maya)
    request_id = maya.get("/store/requests").json()["requests"][0]["id"]
    assert stranger.post(f"/store/requests/{request_id}", json={"action": "flag"}).status_code == 409


def test_a_made_up_cookie_is_replaced():
    client = visitor()
    response = client.get("/demo/orders", headers={"cookie": "visitor=limit:total"})
    assert "limit" not in response.headers["set-cookie"]


def test_everything_saved_is_deleted_after_a_day(database):
    chat(visitor())
    keys = database.keys()
    assert len(keys) == 5  # messages, conversations, refunds and two counters
    assert all(0 < database.ttl(key) <= 24 * 60 * 60 for key in keys)


def test_one_person_cannot_use_up_the_total(monkeypatch):
    monkeypatch.setattr(limits, "MESSAGES_PER_PERSON", 2)
    monkeypatch.setattr(limits, "MESSAGES_IN_TOTAL", 3)
    for _ in range(5):  # a new visitor each time, as if they cleared their cookies
        last = chat(visitor())
    assert last == {"reply": limits.PERSON_REPLY, "outcome": None, "order": None}
    assert chat(visitor(), address="2.2.2.2")["outcome"] == "approve"
    assert chat(visitor(), address="3.3.3.3")["reply"] == limits.TOTAL_REPLY


def test_europe_needs_the_paid_tier(monkeypatch):
    assert chat(visitor(), country="DE")["reply"] == limits.REGION_REPLY
    monkeypatch.setattr(limits, "GEMINI_PAID", True)
    assert chat(visitor(), country="DE")["outcome"] == "approve"
