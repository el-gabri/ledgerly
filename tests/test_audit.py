"""Exercise decision logging without calling an external model."""
from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import pytest

from ledgerly import build_app, logging_utils, run_turn
from ledgerly.llm import OfflineBackend, OpenAIBackend, get_backend
from ledgerly.state import Intent


@pytest.fixture
def records(monkeypatch):
    lines = []
    monkeypatch.setattr(logging_utils._logger, "info", lambda line: lines.append(json.loads(line)))
    return lines


def test_summary_stays_in_case(records):
    class Summarizer(OfflineBackend):
        def generate(self, system, prompt, fallback):
            return "Private summary for alex@example.com"

    app = build_app(backend=Summarizer())
    state = run_turn(app, "case", "I want a human. My email is alex@example.com")
    assert state["escalation"].package["summary"] == "Private summary for alex@example.com"
    assert "alex@example.com" not in json.dumps(records)
    event = next(record for record in records if record["event"] == "human_handoff")
    assert event["trigger"] == "user_requested_human"
    assert (event["conversation_id"], event["turn"]) == ("case", 1)


def test_backend_failure_logs_only_metadata(monkeypatch, records):
    def fail(**kwargs):
        raise RuntimeError("privatecustomertext")

    monkeypatch.setenv("LEDGERLY_LLM_MODE", "openai")
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=fail))
    assert isinstance(get_backend(), OfflineBackend)

    completions = SimpleNamespace(create=fail)
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=lambda: client))
    backend = OpenAIBackend()
    assert backend.classify_intent("My balance") is Intent.ACCOUNT
    assert backend.generate("system", "question", "safe fallback") == "safe fallback"
    assert [r["event"] for r in records] == [
        "llm_backend_fallback", "llm_classify_error", "llm_generate_error",
    ]
    assert all(r["error_type"] == "RuntimeError" and r["fallback"] for r in records)

    message = SimpleNamespace(content="privatecustomertext")
    completions.create = lambda **kwargs: SimpleNamespace(choices=[SimpleNamespace(message=message)])
    assert backend.classify_intent("My balance") is Intent.ACCOUNT
    assert records[-1]["event"] == "llm_classify_invalid_label"
    assert "privatecustomertext" not in json.dumps(records)
