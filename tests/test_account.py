"""Deposit lookups use fixture evidence rather than statement instructions."""
from __future__ import annotations

import json

import pytest

from ledgerly.agents.account import AccountAgent


def test_deposit_request_asks_for_identification(conversation):
    state = conversation("What is the status of my deposit?")
    assert state["current_intent"] == "account"
    assert state["conv_state"] == "RESPONDED"
    assert "date" in state["messages"][-1].content
    assert "statement" not in state["messages"][-1].content.lower()
    assert state["draft"].confidence < 0.5


def test_identified_deposit_returns_recorded_status(conversation):
    state = conversation("What is the status of my deposit on 2026-07-12?")
    assert state["conv_state"] == "RESPONDED"
    content = state["messages"][-1].content
    for fact in ("Salary deposit", "2026-07-12", "+2,150.00", "settled"):
        assert fact in content
    assert state["draft"].confidence == 0.9


@pytest.mark.parametrize("query", [
    "My deposit on 2026-09-01", "My Salary deposit on 2026-09-01", "My bonus deposit",
])
def test_unknown_deposit_is_not_invented(query):
    draft = AccountAgent().answer(query)
    assert draft.confidence < 0.5
    assert "settled" not in draft.content


def test_statement_behavior_preserved(conversation):
    state = conversation("Where is my statement?")
    assert "Settings > Documents" in state["messages"][-1].content


def test_injected_fixture_and_ambiguous_deposit(tmp_path):
    path = tmp_path / "accounts.json"
    path.write_text(json.dumps({
        "currency": "USD", "balance": "27.00",
        "recent_transactions": [
            {"date": "2026-07-12", "description": "Salary deposit", "amount": "+100.00", "status": "settled"},
            {"date": "2026-08-12", "description": "Salary deposit", "amount": "+100.00", "status": "pending"},
        ],
    }), encoding="utf-8")
    agent = AccountAgent(fixtures_path=path)
    assert "27.00" in agent.answer("My balance").content
    assert agent.answer("My salary deposit").confidence < 0.5
    assert "pending" in agent.answer("My deposit on 2026-08-12").content


@pytest.mark.parametrize("detail", ["2026-07-12", "Salary deposit"])
def test_deposit_follow_up_uses_requested_detail(conversation, detail):
    first = conversation("What is the status of my deposit?")
    assert first["pending_lookup"] == "deposit"
    state = conversation(detail)
    assert state["messages"][-2].content == detail
    assert state["messages"][-1].agent == "account"
    assert "Salary deposit" in state["messages"][-1].content
    assert "settled" in state["messages"][-1].content
    assert state["pending_lookup"] is None
    assert state["low_confidence_streak"] == 0


def test_deposit_prompt_expires_on_topic_change(conversation):
    conversation("What is the status of my deposit?")
    product = conversation("What are my transfer limits?")
    assert product["draft"].citations == ["transfer-limits"]
    assert product["pending_lookup"] is None
    assert conversation("2026-07-12")["messages"][-1].agent == "concierge"
    assert "Salary deposit" not in AccountAgent().answer("My account on 2026-07-12").content


def test_unmatched_deposit_follow_up_still_escalates(conversation):
    conversation("What is the status of my deposit?")
    state = conversation("2026-08-01")
    assert state["escalation"].trigger == "low_confidence"
    assert state["pending_lookup"] is None
    assert state["agent_attempts"][-1].agent == "account"
    assert "settled" not in state["draft"].content


def test_restricted_claim_overrides_deposit_context(conversation):
    conversation("What is the status of my deposit?")
    state = conversation("I didn't authorize this deposit on 2026-07-12")
    assert state["escalation"].trigger == "restricted_intent"
    assert len(state["agent_attempts"]) == 1
