"""Who may use the chat online, and how often. Every message there uses the owner's Gemini key."""

import os
from datetime import datetime, timezone

import redis

MESSAGES_PER_PERSON = 40  # a day, counted by internet address, so clearing cookies doesn't help
MESSAGES_IN_TOTAL = 400  # a day, below the 500 that people report for Gemini's free tier

# Google's terms only allow the free tier for visitors outside the EEA, Switzerland and the UK.
# https://ai.google.dev/gemini-api/terms
# If the key is on the paid tier, set GEMINI_PAID=on to let these visitors chat too.
NEEDS_PAID_TIER = set(
    "AT BE BG HR CY CZ DK EE FI FR DE GR HU IE IT LV LT LU MT NL PL PT RO SK SI ES SE "  # EU
    "IS LI NO CH GB".split()
)
GEMINI_PAID = os.environ.get("GEMINI_PAID") == "on"

PERSON_REPLY = "You've reached today's message limit for this demo. Please come back tomorrow."
TOTAL_REPLY = "This demo has reached its message limit for today. Please come back tomorrow."
REGION_REPLY = "Sorry, the chat in this demo isn't available in your country."


def refusal(database: redis.Redis, address: str, country: str) -> str | None:
    """Count this message. Returns what to tell the visitor if it may not be sent, or None."""
    if country in NEEDS_PAID_TIER and not GEMINI_PAID:
        return REGION_REPLY
    today = datetime.now(timezone.utc).date()
    # Refused messages don't reach the total, so one person can't use it up for everyone.
    if _count(database, f"limit:{today}:{address}") > MESSAGES_PER_PERSON:
        return PERSON_REPLY
    if _count(database, f"limit:{today}:total") > MESSAGES_IN_TOTAL:
        return TOTAL_REPLY
    return None


def _count(database: redis.Redis, key: str) -> int:
    steps = database.pipeline()
    steps.incr(key)
    steps.expire(key, 24 * 60 * 60)
    return steps.execute()[0]
