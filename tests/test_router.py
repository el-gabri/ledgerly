"""Routing: intent classification and dispatch decisions."""
from __future__ import annotations

import pytest

from ledgerly.llm import OfflineBackend
from ledgerly.router import _apply_rules
from ledgerly.state import Intent


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("I was charged a fee I don't understand", Intent.BILLING),
        ("How do I reset my password?", Intent.HOW_TO),
        ("What are the transfer limits?", Intent.PRODUCT),
        ("What are my transfer limits?", Intent.PRODUCT),
        ("How do I freeze my card?", Intent.HOW_TO),
        ("How do I unfreeze my card?", Intent.HOW_TO),
        ("How do I cancel my card?", Intent.HOW_TO),
        ("How can I check my wallet?", Intent.ACCOUNT),
        ("What's my balance?", Intent.ACCOUNT),
        ("This app is terrible and not working", Intent.COMPLAINT),
        ("asdf qwerty zzz", Intent.UNKNOWN),
    ],
)
def test_offline_classification(text, expected):
    assert OfflineBackend().classify_intent(text) is expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("There's a charge I didn't make", Intent.FRAUD_CLAIM),
        ("My card was stolen", Intent.FRAUD_CLAIM),
        ("I will contact my lawyer about this", Intent.LEGAL_THREAT),
        ("I will sue.", Intent.LEGAL_THREAT),
        ("Não reconheço esta cobrança", Intent.FRAUD_CLAIM),
        ("Quero falar com um atendente", Intent.HUMAN_REQUEST),
        ("Let me talk to a human please", Intent.HUMAN_REQUEST),
        ("Can I talk to an agent?", Intent.HUMAN_REQUEST),
        ("I want to speak\nto an agent", Intent.HUMAN_REQUEST),
        ("How do I reset my password?", None),  # no rule fires; model decides
    ],
)
def test_rule_layer(text, expected):
    """Restricted intents and human requests are rule decisions, not model ones."""
    assert _apply_rules(text) is expected


def test_account_question_routes_to_account_agent(conversation):
    state = conversation("What's my current balance?")
    assert state["current_intent"] == "account"
    assert state["messages"][-1].agent == "account"
    assert "1,284.50" in state["messages"][-1].content


def test_product_question_routes_to_kb_agent(conversation):
    state = conversation("What are the transfer limits?")
    assert state["current_intent"] == "product"
    assert state["messages"][-1].agent == "kb"
    assert state["draft"].citations == ["transfer-limits"]


def test_howto_question_routes_to_vendor(conversation):
    state = conversation("How do I reset my password?")
    assert state["current_intent"] == "how_to"
    assert state["messages"][-1].agent == "mock_vendor_llm"


def test_intent_shift_mid_conversation(conversation):
    """Routing happens per turn: the same conversation moves across agents."""
    conversation("How do I reset my password?")
    state = conversation("What's my balance?")
    assert state["intent_history"] == ["how_to", "account"]
    assert state["messages"][-1].agent == "account"


@pytest.mark.parametrize("question, intent, agent", [
    ("What are my transfer limits?", "product", "kb"),
    ("How do I freeze my card?", "how_to", "mock_vendor_llm"),
])
def test_task_requests_do_not_return_an_account_snapshot(conversation, question, intent, agent):
    state = conversation(question)
    assert state["current_intent"] == intent
    assert state["messages"][-1].agent == agent
    assert "4821" not in state["messages"][-1].content
    assert "recent transactions" not in state["messages"][-1].content
    if intent == "product":
        assert "2,500 USD" in state["messages"][-1].content


@pytest.mark.parametrize("text", ["My payment failed", "Why did my payment fail?"])
def test_payment_support_uses_documented_troubleshooting(conversation, text):
    state = conversation(text)
    assert state["messages"][-1].agent == "kb"
    assert state["draft"].citations == ["payment-failures"]


def test_payment_history_stays_with_account_agent(conversation):
    state = conversation("Show my payments")
    assert state["messages"][-1].agent == "account"
    assert "Grocery Mart" in state["messages"][-1].content
