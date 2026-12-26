"""Tests for the web server, using FastAPI's test client instead of a real browser."""

from fastapi.testclient import TestClient

from app import main

client = TestClient(main.app)


def test_page_loads():
    assert "Refund chat" in client.get("/").text


def test_chat_returns_only_the_reply(monkeypatch):
    monkeypatch.setattr(main, "handle_message", lambda conversation_id, message: "Hello!")
    response = client.post("/chat", json={"conversation_id": "1", "message": "hi"})
    assert response.json() == {"reply": "Hello!"}


def test_too_long_message_is_rejected():
    response = client.post("/chat", json={"conversation_id": "1", "message": "x" * 2001})
    assert response.status_code == 422  # FastAPI's code for input that fails validation
