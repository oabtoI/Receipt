"""What one shop remembers: its messages, what staff did, its refunds and its conversations.

On your own computer there is one LocalShop, kept in memory and in logs/. Online, every visitor
gets their own OnlineShop in a Redis database, so strangers never see each other's messages.
Both have the same methods, so the rest of the app doesn't care which one it gets.
"""

import json
import os
from dataclasses import replace
from pathlib import Path
from threading import Lock

import redis

from app.orders import ORDERS, Order, find_order

# Vercel sets this when you add a Redis database to the project. Not set on your own computer.
REDIS_URL = os.environ.get("REDIS_URL")
if os.environ.get("VERCEL") and not REDIS_URL:
    # Without a database, every visitor would share one shop and read each other's messages.
    raise RuntimeError("REDIS_URL is missing. Add a Redis database to the Vercel project.")

KEEP_SECONDS = 24 * 60 * 60  # a visitor's shop is deleted a day after they last used it


class Shop:
    """The parts that are the same for both kinds."""

    def find_order(self, order_id: str) -> Order | None:
        order = find_order(order_id)
        if order and self.is_refunded(order.order_id):
            return replace(order, already_refunded=True)
        return order

    def orders(self) -> list[Order]:
        return [self.find_order(order_id) for order_id in ORDERS]


class LocalShop(Shop):
    def __init__(self, folder: Path = Path("logs")):
        # One line of JSON each. Kept apart, so the bot's own decisions are never changed afterwards.
        self.files = {"messages": folder / "messages.jsonl", "actions": folder / "store_actions.jsonl"}
        # In memory, so restarting the app clears them.
        self.refunded: set[str] = set()
        self.conversations: dict[str, list[dict]] = {}
        self.lock = Lock()

    def is_refunded(self, order_id: str) -> bool:
        return order_id in self.refunded

    def mark_refunded(self, order_id: str) -> bool:
        """True for the first caller only, so two requests at once can't both refund an order."""
        with self.lock:
            if order_id in self.refunded:
                return False
            self.refunded.add(order_id)
            return True

    def conversation(self, conversation_id: str) -> list[dict]:
        return self.conversations.get(conversation_id, [])

    def save_conversation(self, conversation_id: str, turns: list[dict]) -> None:
        self.conversations[conversation_id] = turns

    def add_line(self, log: str, line: dict) -> None:
        """Add one line to a log: "messages" or "actions"."""
        file = self.files[log]
        file.parent.mkdir(exist_ok=True)
        with file.open("a", encoding="utf-8") as opened:
            opened.write(json.dumps(line) + "\n")

    def lines(self, log: str) -> list[dict]:
        if not self.files[log].exists():
            return []
        with self.files[log].open(encoding="utf-8") as opened:
            return [json.loads(line) for line in opened]


class OnlineShop(Shop):
    def __init__(self, database: redis.Redis, visitor: str):
        self.database = database
        self.visitor = visitor

    def is_refunded(self, order_id: str) -> bool:
        return bool(self.database.sismember(self._key("refunded"), order_id))

    def mark_refunded(self, order_id: str) -> bool:
        """True for the first caller only. SADD says how many items were new, in one step."""
        return self._write("refunded", "sadd", order_id) == 1

    def conversation(self, conversation_id: str) -> list[dict]:
        turns = self.database.hget(self._key("conversations"), conversation_id)
        return json.loads(turns) if turns else []

    def save_conversation(self, conversation_id: str, turns: list[dict]) -> None:
        self._write("conversations", "hset", conversation_id, json.dumps(turns))

    def add_line(self, log: str, line: dict) -> None:
        self._write(log, "rpush", json.dumps(line))

    def lines(self, log: str) -> list[dict]:
        return [json.loads(line) for line in self.database.lrange(self._key(log), 0, -1)]

    def _key(self, name: str) -> str:
        return f"visitor:{self.visitor}:{name}"

    def _write(self, name: str, command: str, *values):
        """Run one Redis command, and restart the countdown to deleting this visitor's data."""
        steps = self.database.pipeline()
        getattr(steps, command)(self._key(name), *values)
        for each in ("refunded", "conversations", "messages", "actions"):
            steps.expire(self._key(each), KEEP_SECONDS)
        return steps.execute()[0]
