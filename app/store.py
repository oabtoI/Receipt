"""The store's side: lists the refund requests in the log, and saves what staff decide."""

from datetime import datetime, timezone
from threading import Lock

from app.rules import AUTO_REFUND_LIMIT_CENTS, REFUND_WINDOW_DAYS, RISK_THRESHOLD, Outcome
from app.shop import Shop

# Only one staff action at a time, so a request can't be approved and denied at once.
staff_lock = Lock()

# Every rule in rules.py in the order it is checked, in words for the page.
RULES = {
    "identity_not_verified": "Order and email don't match",
    "already_refunded": "Already refunded",
    "high_risk": f"Risk score is {RISK_THRESHOLD:.2f} or more",
    "unverified_claim": "Claim we can't check",
    "not_delivered": "Not delivered yet",
    "final_sale": "Final sale",
    "outside_window": f"Delivered over {REFUND_WINDOW_DAYS} days ago",
    "over_auto_limit": f"Costs more than ${AUTO_REFUND_LIMIT_CENTS // 100}",
    "within_policy": "None of the above",
}


class NotAllowed(Exception):
    """Staff asked for something that can't be done, such as refunding an order twice."""


def list_requests(shop: Shop) -> list[dict]:
    """Every message that led to a decision, newest first, with what staff did about it."""
    requests = {}
    messages = {}  # conversation id -> what the customer has said so far
    for entry in shop.lines("messages"):
        # Skip failed messages, and lines from before the log had ids.
        if "error" in entry or "id" not in entry:
            continue
        said = messages.setdefault(entry["conversation_id"], [])
        said.append(entry["message"])
        if "decision" not in entry:
            continue
        score = entry["risk_score"]
        requests[entry["id"]] = {
            "id": entry["id"],
            "time": entry["time"],
            # All of them, because the risk score is the highest of the whole conversation.
            "messages": list(said),
            "order_id": entry["llm_answer"]["order_id"].strip().upper(),
            "email": entry["llm_answer"]["email"].strip(),
            "order": entry["order"],
            "risk_score": score if 0 <= score <= 1 else None,  # JSON has no NaN
            "risk_cleared": entry.get("second_opinion") == "honest",
            "decision": entry["decision"],
            "rule": entry["rule"],
            "staff_decision": None,
            "flagged": False,
        }

    for line in shop.lines("actions"):
        request = requests.get(line["request_id"])
        if request is None:  # the message log was deleted
            continue
        if line["action"] in ("approve", "deny"):
            request["staff_decision"] = line["action"]
        else:
            request["flagged"] = line["action"] == "flag"
    return list(requests.values())[::-1]


def act(shop: Shop, request_id: str, action: str) -> None:
    """Save one staff action: approve, deny, flag or unflag."""
    with staff_lock:
        request = next((r for r in list_requests(shop) if r["id"] == request_id), None)
        if request is None:
            raise NotAllowed("This request is no longer in the log.")
        if action in ("approve", "deny"):
            if request["decision"] != Outcome.HUMAN_REVIEW.value or request["staff_decision"]:
                raise NotAllowed("This request already has a decision.")
        if action == "approve":
            order = shop.find_order(request["order"]["order_id"])
            if order.already_refunded or not shop.mark_refunded(order.order_id):
                raise NotAllowed("This order has already been refunded.")
        shop.add_line("actions", {
            "time": datetime.now(timezone.utc).isoformat(),
            "request_id": request_id,
            "action": action,
        })
