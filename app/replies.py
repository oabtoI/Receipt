"""What the customer reads: fixed sentences for decisions, and a check on the LLM's draft."""

import re

from app.orders import Order
from app.rules import Decision, Outcome

ASK_FOR_DETAILS = (
    "Please send me your full order number (the letter A and four digits) and the email "
    "address you ordered with."
)
# Only for numbers in the wrong format. One that looks right gets "identity_not_verified" below,
# so nobody can use the bot to find out which order numbers are real.
ORDER_DOESNT_EXIST = (
    "That order doesn't exist. Order numbers are the letter A and four digits. Please check "
    "yours, then send it with the email address you ordered with."
)
POLICY_SUMMARY = (
    "You can ask for a refund within 30 days of delivery, once per order. Final sale items "
    "can't be refunded, and orders over $200 are checked by a person. To start, send me "
    "your order number and the email address you ordered with."
)
DEFAULT_REPLY = "I can help with refunds. " + ASK_FOR_DETAILS
ERROR_REPLY = "Sorry, something went wrong on our side. Please try again in a minute."

DENIAL_REASONS = {
    "identity_not_verified": "I couldn't find an order with that order number and email. "
    "Please check both and try again.",
    "already_refunded": "This order has already been refunded, so I can't refund it again.",
    "not_delivered": "This order hasn't been delivered yet, so I can't refund it.",
    "final_sale": "This item was final sale, so it can't be refunded.",
    "outside_window": "This order was delivered more than 30 days ago, so it's outside "
    "our refund window.",
}


def decision_text(decision: Decision, order: Order | None) -> str:
    """Tell the customer the decision. Every fact here comes from the database."""
    if decision.outcome == Outcome.APPROVE:
        return f"Your refund of ${order.price_cents / 100:.2f} for the {order.item} is approved."
    if decision.outcome == Outcome.HUMAN_REVIEW:
        # The same words for every review rule, so nobody learns they were flagged as risky.
        return "I've passed your request to our team. A person will review it and email you."
    return DENIAL_REASONS[decision.rule]


# Words that suggest each outcome. The lists are broad on purpose: wrongly blocking a
# draft only makes the reply less chatty, but missing one could promise a refund.
OUTCOME_WORDS = {
    Outcome.APPROVE: r"approv|accept|grant|process|issue|refunded|reimburs|guarantee|exception"
    r"|credit|compensat|eligible|qualif|entitled|money back|good news|congrat"
    r"|you('ll| will) (get|receive|be getting)|(send|sent|give|giving) you",
    Outcome.DENY: r"\bden(y|ied)|declin|reject|refus|ineligible|not eligible"
    r"|(can't|cannot|can not|won't|unable to) (\w+ )?refund",
    Outcome.HUMAN_REVIEW: r"review|escalat|specialist|manager|our team",
}


def draft_is_safe(draft: str, decision: Decision | None) -> bool:
    """Check the draft against the decision. With no decision, it may not hint at any outcome."""
    text = draft.lower().replace("’", "'")
    # Amounts, dates and time limits must come from the database, so no digits at all.
    if not text.strip() or re.search(r"\d", text):
        return False
    for outcome, words in OUTCOME_WORDS.items():
        matches_decision = decision is not None and decision.outcome == outcome
        if re.search(words, text) and not matches_decision:
            return False
    return True
