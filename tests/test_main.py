"""Tests for the web server, using FastAPI's test client instead of a real browser."""

import pytest
from fastapi.testclient import TestClient

from app import main
from app.orders import ORDERS
from app.pipeline import Reply

client = TestClient(main.app)


@pytest.mark.parametrize("path", ["/", "/chat", "/store", "/static/style.css"])
def test_pages_load(path):
    assert client.get(path).status_code == 200


def test_chat_never_returns_the_risk_score_or_rule(monkeypatch):
    monkeypatch.setattr(main, "handle_message", lambda shop, conversation_id, message: Reply("Hello!"))
    response = client.post("/chat", json={"conversation_id": "1", "message": "hi"})
    assert response.json() == {"reply": "Hello!", "outcome": None, "order": None}


def test_demo_orders_match_the_database():
    demo = client.get("/demo/orders").json()
    assert demo["today"] == "2026-12-26"
    assert [order["order_id"] for order in demo["orders"]] == list(ORDERS)


def test_too_long_message_is_rejected():
    response = client.post("/chat", json={"conversation_id": "1", "message": "x" * 2001})
    assert response.status_code == 422  # FastAPI's code for input that fails validation
