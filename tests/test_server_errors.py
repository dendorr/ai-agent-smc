"""Smoke tests: server error responses must not leak exception text.

Agent loading is patched like the other tests so no ChromaDB is opened; any
agent that still fails to load is only logged by server.load_agents.
"""

import asyncio
import os
import sys
from types import SimpleNamespace
from unittest import mock

import pytest
from fastapi.testclient import TestClient
from starlette.requests import Request

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))

with mock.patch("chromadb.PersistentClient"), mock.patch("embeddings.open_collection"):
    import server  # noqa: E402

SECRET = "secret /path"


async def _boom(*_args, **_kwargs):
    raise RuntimeError(SECRET)


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(server, "AGENT_API_KEY", "")
    monkeypatch.setattr(server, "AGENTS", {"agent-fake": SimpleNamespace(search=_boom)})
    return TestClient(server.app, raise_server_exceptions=False)


@pytest.mark.parametrize("stream", [False, True])
def test_chat_error_hides_exception(client, stream):
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "agent-fake",
            "messages": [{"role": "user", "content": "ciao"}],
            "stream": stream,
        },
    )
    assert response.status_code == (200 if stream else 500)
    assert "secret" not in response.text
    assert server.GENERIC_ERROR_MESSAGE in response.text


def test_global_handler_hides_exception():
    request = Request({
        "type": "http",
        "method": "GET",
        "path": "/",
        "headers": [],
        "query_string": b"",
        "server": ("test", 80),
        "scheme": "http",
    })
    response = asyncio.run(server.global_exception_handler(request, RuntimeError(SECRET)))
    assert response.status_code == 500
    assert b"secret" not in response.body
    assert b"internal_error" in response.body
