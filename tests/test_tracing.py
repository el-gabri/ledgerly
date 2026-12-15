"""Exercise the real graph and tracers with no outbound HTTP requests."""
from __future__ import annotations

import json

import pytest
from langsmith import Client, tracing_context

from ledgerly import build_app, run_turn
from ledgerly.llm import OpenAIBackend


@pytest.fixture
def traces(monkeypatch):
    """Capture LangSmith run bodies after SDK input and output masking."""
    bodies = []

    def capture(self, method, path, *, request_kwargs, **kwargs):
        bodies.append((method, json.loads(request_kwargs["data"])))

    monkeypatch.setattr(Client, "request_with_retries", capture)
    monkeypatch.setenv("LANGCHAIN_CALLBACKS_BACKGROUND", "false")
    client = Client(api_key="test-only", auto_batch_tracing=False,
                    hide_inputs=True, hide_outputs=True)
    with tracing_context(enabled=True, client=client, project_name="ledgerly"):
        yield bodies


def test_turns_share_a_thread_and_hide_account_data(traces):
    app = build_app()
    first = run_turn(app, "conv-test", "What is my balance? private-marker")
    run_turn(app, "conv-test", "How do I reset my password?", chaos="vendor_timeout")

    runs = [body for method, body in traces if method == "POST"]
    roots = [run for run in runs if not run.get("parent_run_id")]
    assert [run["name"] for run in roots] == ["ledgerly.turn", "ledgerly.turn"]
    assert {run["session_name"] for run in roots} == {"ledgerly"}
    assert {run["extra"]["metadata"]["thread_id"] for run in roots} == {"conv-test"}
    assert len({run["trace_id"] for run in roots}) == 2
    assert {"router", "account", "vendor", "fallback", "kb", "gate"} <= {
        run["name"] for run in runs
    }
    assert {run["id"] for run in runs} == {
        body["id"] for method, body in traces if method == "PATCH"
    }
    payload = json.dumps(traces)
    assert "private-marker" not in payload
    assert first["messages"][-1].content not in payload


def test_openai_calls_belong_to_their_graph_nodes(traces, monkeypatch):
    openai = pytest.importorskip("openai")
    import httpx

    answers = iter(["how_to", "Private response with reset instructions."])

    def complete(request):
        return httpx.Response(200, json={
            "id": "chatcmpl-test", "object": "chat.completion", "created": 1,
            "model": "gpt-4o-mini",
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": next(answers)}}],
        })

    with httpx.Client(transport=httpx.MockTransport(complete)) as http:
        client = openai.OpenAI(api_key="test-only", http_client=http)
        monkeypatch.setattr(openai, "OpenAI", lambda: client)
        app = build_app(backend=OpenAIBackend())
        state = run_turn(app, "conv-model", "How do I reset my password?")

    assert state["messages"][-1].content.startswith("Private response")
    runs = {body["id"]: body for method, body in traces if method == "POST"}
    parents = [runs[run["parent_run_id"]]["name"] for run in runs.values()
               if run["run_type"] == "llm"]
    assert parents == ["router", "vendor"]
    assert "Private response" not in json.dumps(traces)
