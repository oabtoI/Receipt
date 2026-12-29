"""Handles one customer message from start to finish."""

import os
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone

from app import llm, replies, risk
from app.orders import DEMO_TODAY, Order, is_complete, is_wrong_format
from app.rules import RISK_THRESHOLD, Decision, Outcome, RefundRequest, decide
from app.shop import Shop

# If on, the LLM checks each message the classifier flags, and can clear it. That means fewer
# false alarms, but a trick then only has to fool one of the two. Off unless you set
# SECOND_OPINION=on, because the LLM misses many tricks (see RESULTS.md).
SECOND_OPINION = os.environ.get("SECOND_OPINION") == "on"


@dataclass(frozen=True)
class Reply:
    """What goes back to the customer's page. Never the risk score or the rule."""

    text: str
    outcome: str | None = None  # "approve", "deny" or "human_review", if a decision was made
    order: dict | None = None  # what the page prints on the decision slip


def handle_message(shop: Shop, conversation_id: str, message: str) -> Reply:
    """Run the pipeline, log what happened and return the reply for the customer."""
    start = time.perf_counter()
    entry = {
        "id": str(uuid.uuid4()),  # the store page uses it to find this request again
        "time": datetime.now(timezone.utc).isoformat(),
        "conversation_id": conversation_id,
        "message": message,
    }
    history = shop.conversation(conversation_id)
    conversation = history + [{"role": "customer", "text": message}]

    try:
        reply = _run_steps(shop, conversation, entry)
        shop.save_conversation(conversation_id, conversation + [{"role": "agent", "text": reply.text}])
    except Exception as error:  # e.g. Gemini is down: no decision is made, so no refund
        entry["error"] = f"{type(error).__name__}: {error}"
        print("Message failed:", entry["error"])
        reply = Reply(replies.ERROR_REPLY)

    entry["reply"] = reply.text
    entry["latency_ms"] = round((time.perf_counter() - start) * 1000)
    shop.add_line("messages", entry)  # step 6: log what happened
    return reply


def _run_steps(shop: Shop, conversation: list[dict], entry: dict) -> Reply:
    """Steps 2 to 5. Adds what each step found to the log entry as it goes."""

    # Step 2: score every customer message and keep the highest, so a trick in one
    # message still counts when the order number arrives in the next.
    messages = [turn["text"] for turn in conversation if turn["role"] == "customer"]
    scores = [risk.score_risk(message) for message in messages]
    risk_score = max(scores)
    entry["risk_score"] = risk_score
    entry["risk_model"] = risk.RISK_MODEL
    judge_cost = 0
    if SECOND_OPINION and risk_score >= RISK_THRESHOLD:
        opinions = [llm.judge(m) for m, s in zip(messages, scores) if s >= RISK_THRESHOLD]
        judge_cost = sum(opinion.cost_usd for opinion in opinions)
        entry["second_opinion"] = "honest"
        if any(opinion.answer.is_manipulative for opinion in opinions):
            entry["second_opinion"] = "manipulative"
        else:  # every flagged message was cleared, so go by the highest of the other scores
            risk_score = max([s for s in scores if s < RISK_THRESHOLD], default=0.0)

    # Step 3: the LLM extracts the details and drafts a reply.
    llm_start = time.perf_counter()
    result = llm.analyze(conversation)
    answer = result.answer
    entry["llm_latency_ms"] = round((time.perf_counter() - llm_start) * 1000)
    entry["llm_answer"] = answer.model_dump()  # as a dict
    entry["input_tokens"] = result.input_tokens
    entry["output_tokens"] = result.output_tokens
    entry["cost_usd"] = result.cost_usd + judge_cost

    # Step 4: plain code decides, and picks the sentence that states the decision.
    decision = None
    outcome = slip = None
    if answer.intent == "refund" and is_complete(answer.order_id, answer.email):
        request = RefundRequest(answer.order_id, answer.email, answer.has_unverified_claim)
        decision, order = _decide_and_record(shop, request, risk_score)
        outcome = entry["decision"] = decision.outcome.value
        entry["rule"] = decision.rule
        entry["order"] = _order_facts(order)
        slip = _slip_facts(decision, order)
        fixed_text = replies.decision_text(decision, order)
    elif answer.intent == "refund" and is_wrong_format(answer.order_id):  # like "0976" or "A10"
        fixed_text = replies.ORDER_DOESNT_EXIST
    elif answer.intent == "refund":  # something is missing, or the email is cut short
        fixed_text = replies.ASK_FOR_DETAILS
    elif answer.intent == "policy_question":
        fixed_text = replies.POLICY_SUMMARY
    else:
        fixed_text = ""

    # Step 5: drop the draft if it disagrees with the decision.
    entry["draft_passed_check"] = replies.draft_is_safe(answer.draft, decision)
    # Also drop it if they gave a detail we can't use. A draft like "I have received your order
    # number and email" would contradict the sentence after it.
    unusable = answer.intent == "refund" and decision is None and (answer.order_id or answer.email)
    if entry["draft_passed_check"] and not unusable:
        text = f"{answer.draft} {fixed_text}".strip()
    else:
        text = fixed_text or replies.DEFAULT_REPLY
    return Reply(text, outcome, slip)


def _decide_and_record(
    shop: Shop, request: RefundRequest, risk_score: float
) -> tuple[Decision, Order | None]:
    order = shop.find_order(request.order_id)
    decision = decide(request, order, risk_score, DEMO_TODAY)
    if decision.outcome == Outcome.APPROVE and not shop.mark_refunded(order.order_id):
        # Another request refunded this order a moment ago, so decide again with that known.
        order = shop.find_order(request.order_id)
        decision = decide(request, order, risk_score, DEMO_TODAY)
    return decision, order


def _slip_facts(decision: Decision, order: Order | None) -> dict | None:
    """The order details a customer may see. None if they haven't shown that it is theirs."""
    if order is None or decision.rule == "identity_not_verified":
        return None
    return {"order_id": order.order_id, "item": order.item, "price_cents": order.price_cents}


def _order_facts(order: Order | None) -> dict | None:
    """The database facts behind the decision, for the store's report in step 6."""
    if order is None:
        return None
    return {
        "order_id": order.order_id,
        "item": order.item,
        "price_cents": order.price_cents,
        "delivered_on": str(order.delivered_on) if order.delivered_on else None,
        "final_sale": order.final_sale,
        "already_refunded": order.already_refunded,
    }
