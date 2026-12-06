"""Smoke tests: Open WebUI background tasks bypass the agents."""

import os
import sys
from types import SimpleNamespace
from unittest import mock

import pytest
from fastapi.testclient import TestClient

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))

with mock.patch("chromadb.PersistentClient"), mock.patch("embeddings.open_collection"):
    import server  # noqa: E402

TASK = "### Task:\nGenerate a concise, 3-5 word title for the chat."


async def _must_not_run(*_args, **_kwargs):
    raise AssertionError("agent called for a task request")


async def _fake_complete(model, system, user, **_kwargs):
    assert model == server.LLM_MODEL_FAST and user == TASK
    return "Titolo breve"


async def _fake_stream(model, system, user, **_kwargs):
    assert model == server.LLM_MODEL_FAST and user == TASK
    for token in ("Titolo ", "breve"):
        yield token


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(server, "AGENT_API_KEY", "")
    monkeypatch.setattr(server, "AGENTS", {"agent-fake": SimpleNamespace(search=_must_not_run)})
    monkeypatch.setattr(server, "chat_complete", _fake_complete)
    monkeypatch.setattr(server, "chat_complete_stream", _fake_stream)
    return TestClient(server.app, raise_server_exceptions=False)


@pytest.mark.parametrize("stream", [False, True])
def test_task_request_passes_through(client, stream):
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "agent-fake",
            "messages": [{"role": "user", "content": TASK}],
            "stream": stream,
        },
    )
    assert response.status_code == 200
    if stream:
        assert '"Titolo "' in response.text and '"breve"' in response.text
        assert "[DONE]" in response.text
    else:
        assert response.json()["choices"][0]["message"]["content"] == "Titolo breve"
