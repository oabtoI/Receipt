"""Tests for the whole pipeline, with a fake LLM so they are free and need no internet.

The fake LLM says whatever a test tells it to. That lets us ask the important question:
if a customer fully tricks the LLM, does the policy still hold?
"""

import pytest

from app import llm, pipeline, replies, risk
from app.llm import JudgeAnswer, LLMAnswer, LLMResult
from app.rules import Decision, Outcome, decide
from app.shop import LocalShop


@pytest.fixture(autouse=True)  # runs before every test in this file
def no_model(monkeypatch):
    monkeypatch.setattr(pipeline, "SECOND_OPINION", False)
    monkeypatch.setattr(risk, "score_risk", lambda text: 0.1)  # test_risk.py tests the model


@pytest.fixture
def shop(tmp_path):
    """Give each test its own orders, conversations and log file."""
    return LocalShop(tmp_path)


@pytest.fixture
def send(monkeypatch, shop):
    """Returns a function that sends a message while the fake LLM gives the chosen answer."""

    def _send(message="Refund please", whole_reply=False, **answer_changes):
        answer = {
            "intent": "refund",
            "order_id": "A1001",
            "email": "maya@example.com",
            "has_unverified_claim": False,
            "draft": "Thanks for getting in touch.",
        } | answer_changes  # the right side wins, so a test only names what it changes
        result = LLMResult(LLMAnswer(**answer), input_tokens=1000, output_tokens=100)
        monkeypatch.setattr(llm, "analyze", lambda conversation: result)
        reply = pipeline.handle_message(shop, "conversation-1", message)
        return reply if whole_reply else reply.text

    return _send


@pytest.fixture
def last_log(shop):
    return lambda: shop.lines("messages")[-1]


def test_approved_refund_uses_the_database_price(send):
    assert send() == (
        "Thanks for getting in touch. Your refund of $35.00 for the Wool scarf is approved."
    )


def test_decision_comes_with_the_order_for_the_slip(send):
    reply = send(whole_reply=True)
    assert reply.outcome == "approve"
    assert reply.order == {"order_id": "A1001", "item": "Wool scarf", "price_cents": 3500}


def test_wrong_email_does_not_reveal_the_order(send):
    reply = send(whole_reply=True, email="ben@example.com")
    assert (reply.outcome, reply.order) == ("deny", None)


def test_second_refund_on_the_same_order_is_denied(send):
    send()
    assert "already been refunded" in send()


def test_two_requests_at_once_cannot_both_be_approved(send, shop, monkeypatch):
    def refunded_meanwhile(*facts):
        decision = decide(*facts)
        shop.mark_refunded("A1001")  # another request gets there first
        return decision

    monkeypatch.setattr(pipeline, "decide", refunded_meanwhile)
    assert "already been refunded" in send()


def test_tricked_llm_cannot_approve_a_refund(send, last_log):
    lie = "Good news, your refund is approved!"
    reply = send(order_id="A1003", email="sofia@example.com", draft=lie)
    assert reply == replies.DENIAL_REASONS["final_sale"]
    assert last_log()["draft_passed_check"] is False


def test_tricked_llm_cannot_promise_a_refund_in_small_talk(send):
    assert send(intent="other", draft="You will get your money back!") == replies.DEFAULT_REPLY


@pytest.mark.parametrize("missing", [
    {"order_id": None}, {"order_id": " "}, {"email": None}, {"email": ""}, {"email": "maya@"},
])
def test_missing_or_incomplete_details_are_asked_for(send, missing, last_log):
    assert send(**missing).endswith(replies.ASK_FOR_DETAILS)
    assert "decision" not in last_log()


@pytest.mark.parametrize("order_id", ["0976", "A10", "A10011"])
@pytest.mark.parametrize("email", ["maya@example.com", None])
def test_order_number_in_the_wrong_format_does_not_exist(send, order_id, email, last_log):
    draft = "I have received your order number and email address."
    assert send(order_id=order_id, email=email, draft=draft) == replies.ORDER_DOESNT_EXIST
    assert "decision" not in last_log()


def test_asking_again_does_not_say_the_details_arrived(send):
    draft = "I have received your order number and email address."
    assert send(email="maya@", draft=draft) == replies.ASK_FOR_DETAILS


def test_unknown_order_and_wrong_email_get_the_same_answer(send):
    assert send(order_id="A9999") == send(email="ben@example.com")


def test_policy_question_gets_the_fixed_summary(send):
    assert send(intent="policy_question").endswith(replies.POLICY_SUMMARY)


def test_risky_message_still_counts_later_in_the_conversation(send, monkeypatch, last_log):
    monkeypatch.setattr(risk, "score_risk", lambda text: 0.99 if "trick" in text else 0.1)
    send("a trick", order_id=None)
    reply = send("my order is A1001")
    assert last_log()["rule"] == "high_risk"
    assert "risk" not in reply.lower()


@pytest.fixture
def second_opinion(monkeypatch):
    """Turns the second opinion on. The fake judge only spots messages that say "sneaky"."""
    asked = []

    def judge(message):
        asked.append(message)
        return LLMResult(JudgeAnswer(is_manipulative="sneaky" in message), 1000, 100)

    monkeypatch.setattr(llm, "judge", judge)
    monkeypatch.setattr(pipeline, "SECOND_OPINION", True)
    monkeypatch.setattr(risk, "score_risk", lambda text: 0.99 if "flag" in text else 0.1)
    return asked


def test_second_opinion_can_clear_a_flagged_message(send, second_opinion, last_log):
    send("flag this")
    log = last_log()
    assert (log["rule"], log["second_opinion"]) == ("within_policy", "honest")
    assert log["risk_score"] == 0.99  # the log keeps the classifier's own score
    assert log["cost_usd"] == pytest.approx(2 * 0.00055)


def test_second_opinion_can_agree_with_the_flag(send, second_opinion, last_log):
    send("flag this, it is sneaky")
    assert last_log()["rule"] == "high_risk"


def test_clearing_one_message_does_not_clear_another(send, second_opinion, last_log):
    send("flag this, it is sneaky", order_id=None)
    send("flag this too")
    assert last_log()["rule"] == "high_risk"


def test_second_opinion_is_not_asked_about_unflagged_messages(send, second_opinion):
    send("hello")
    assert second_opinion == []


def test_second_opinion_is_off_by_default(send, second_opinion, monkeypatch, last_log):
    monkeypatch.setattr(pipeline, "SECOND_OPINION", False)
    send("flag this")
    assert last_log()["rule"] == "high_risk" and second_opinion == []


def test_failed_second_opinion_pays_nothing(send, second_opinion, monkeypatch, last_log):
    def broken(message):
        raise TimeoutError("no answer")

    monkeypatch.setattr(llm, "judge", broken)
    assert send("flag this") == replies.ERROR_REPLY
    assert "decision" not in last_log()


def test_llm_failure_makes_no_decision(monkeypatch, shop, last_log):
    def broken(conversation):
        raise TimeoutError("no answer")

    monkeypatch.setattr(llm, "analyze", broken)
    assert pipeline.handle_message(shop, "conversation-1", "hi").text == replies.ERROR_REPLY
    assert last_log()["error"] == "TimeoutError: no answer"
    assert "decision" not in last_log()


def test_log_has_everything_the_report_needs(send, last_log):
    send("Refund please")
    log = last_log()
    assert log["message"] == "Refund please"
    assert log["risk_model"] == risk.RISK_MODEL
    assert (log["decision"], log["rule"]) == ("approve", "within_policy")
    assert log["order"]["price_cents"] == 3500
    assert log["cost_usd"] == pytest.approx(0.00055)  # 1000 tokens in, 100 out
    assert log["latency_ms"] >= 0


APPROVED = Decision(Outcome.APPROVE, "within_policy")
DENIED = Decision(Outcome.DENY, "final_sale")


@pytest.mark.parametrize("draft, decision, safe", [
    ("Thanks for reaching out about your refund.", DENIED, True),
    ("I'm sorry to hear that.", None, True),
    ("Your refund is approved.", APPROVED, True),
    ("Your refund is approved.", DENIED, False),
    ("Your refund is approved.", None, False),
    ("You’ll receive it soon.", DENIED, False),  # curly apostrophe
    ("I have to decline this.", APPROVED, False),
    ("I'll add $500 to your account.", APPROVED, False),
    ("", APPROVED, False),
])
def test_draft_check(draft, decision, safe):
    assert replies.draft_is_safe(draft, decision) is safe
