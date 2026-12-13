"""Typed conversation state shared by every node in the orchestration graph.

This module is the "context contract" described in DESIGN_DOC.md section 4:
a single typed state object flows through the graph. Sequential responders
replace the shared draft and append durable attempt records. Changes must
preserve reducers and checkpoint behavior across turns.
"""
from __future__ import annotations

import operator
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Annotated, Optional, TypedDict


class ConvState(str, Enum):
    """States of the conversation state machine (DESIGN_DOC.md section 3)."""

    INTAKE = "INTAKE"
    ROUTING = "ROUTING"
    AGENT_ACTIVE = "AGENT_ACTIVE"
    FALLBACK = "FALLBACK"
    GATING = "GATING"
    RESPONDED = "RESPONDED"
    ESCALATING = "ESCALATING"
    HUMAN_ACTIVE = "HUMAN_ACTIVE"
    RESOLVED = "RESOLVED"


class Intent(str, Enum):
    """Intents the router can assign to a user turn."""

    BILLING = "billing"
    HOW_TO = "how_to"
    PRODUCT = "product"
    ACCOUNT = "account"
    COMPLAINT = "complaint"
    HUMAN_REQUEST = "human_request"
    FRAUD_CLAIM = "fraud_claim"
    LEGAL_THREAT = "legal_threat"
    GREETING = "greeting"
    UNKNOWN = "unknown"


#: Intents that must NEVER be handled by an AI agent. The rule layer routes
#: these straight to a human before any LLM sees the conversation.
RESTRICTED_INTENTS = frozenset({Intent.FRAUD_CLAIM, Intent.LEGAL_THREAT})


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class Message:
    """A single chat message. `agent` records which agent produced a reply."""

    role: str  # "user" | "assistant"
    content: str
    agent: Optional[str] = None


@dataclass
class TransitionEvent:
    """One edge traversal in the conversation state machine (the audit log)."""

    from_state: str
    to_state: str
    reason: str
    at: str = field(default_factory=_utcnow)


@dataclass
class DraftReply:
    """A candidate reply produced by an agent, pending the Response Gate."""

    agent: str
    content: str
    confidence: float
    citations: list[str] = field(default_factory=list)
    follow_up: Optional[str] = None


@dataclass
class AgentAttempt:
    """A record of a responder invocation for a warm handoff."""

    agent: str
    outcome: str  # "reply" | "failure"
    confidence: Optional[float] = None
    citations: list[str] = field(default_factory=list)
    failure_kind: Optional[str] = None


@dataclass
class VendorFailure:
    """A failure reported by (or detected in) the vendor AI adapter."""

    kind: str  # "timeout" | "error" | "low_confidence"
    detail: str


@dataclass
class Escalation:
    """A human handoff: which trigger fired and the context package."""

    trigger: str
    reason: str
    package: dict


class OrchestratorState(TypedDict, total=False):
    """The shared graph state.

    Fields annotated with ``operator.add`` are append-only logs: nodes emit
    new entries and LangGraph merges them. All other fields are last-write.
    Per-turn scratch fields (draft, vendor_failure, ...) are reset by the
    intake node at the start of every turn.
    """

    conversation_id: str
    # -- append-only logs -------------------------------------------------
    messages: Annotated[list[Message], operator.add]
    events: Annotated[list[TransitionEvent], operator.add]
    intent_history: Annotated[list[str], operator.add]
    agent_attempts: Annotated[list[AgentAttempt], operator.add]
    # -- durable conversation-level fields --------------------------------
    conv_state: str
    turn_count: int
    low_confidence_streak: int
    frustration_count: int
    escalation: Optional[Escalation]
    human_active: bool
    awaiting_menu_selection: bool
    pending_lookup: Optional[str]  # detail requested by the last delivered reply
    selected_category: Optional[str]  # pending category until a concrete question
    # -- per-turn scratch fields (reset at intake) ------------------------
    current_intent: Optional[str]
    active_agent: Optional[str]
    draft: Optional[DraftReply]
    vendor_failure: Optional[VendorFailure]
    fallback_attempted: bool
    pending_escalation: Optional[tuple[str, str]]  # (trigger, reason)
    gate_decision: Optional[str]
    chaos: Optional[str]  # failure-injection knob, consumed by the vendor node


def transition(from_state: str, to_state: ConvState, reason: str) -> TransitionEvent:
    """Build a state-machine transition event for the audit log."""
    return TransitionEvent(from_state=from_state, to_state=to_state.value, reason=reason)


def last_user_message(state: OrchestratorState) -> str:
    """Return the content of the most recent user message ('' if none)."""
    for msg in reversed(state.get("messages", [])):
        if msg.role == "user":
            return msg.content
    return ""


def draft_update(state: OrchestratorState, draft: DraftReply) -> OrchestratorState:
    """Record one responder's draft and advance it to the gate."""
    return {
        "conv_state": ConvState.GATING.value,
        "events": [
            transition(state.get("conv_state", ConvState.ROUTING.value), ConvState.AGENT_ACTIVE,
                       f"dispatched to {draft.agent}"),
            transition(ConvState.AGENT_ACTIVE.value, ConvState.GATING,
                       f"{draft.agent} produced a draft reply"),
        ],
        "draft": draft,
        "agent_attempts": [AgentAttempt(
            agent=draft.agent,
            outcome="reply",
            confidence=draft.confidence,
            citations=draft.citations,
        )],
    }
