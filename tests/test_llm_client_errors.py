"""Smoke tests for LLM error propagation in scripts/llm_client.py.

The AsyncOpenAI client is replaced by a fake that raises openai exceptions, so
no test reaches Ollama. ChromaDB opening is patched when importing
financial_agent, as in test_financial_sql_guard.py.
"""

import asyncio
import os
import sys
from types import SimpleNamespace
from unittest import mock

import httpx
import openai
import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))

import llm_client  # noqa: E402

with mock.patch("chromadb.PersistentClient"), mock.patch("embeddings.open_collection"):
    import financial_agent as fa  # noqa: E402


_REQUEST = httpx.Request("POST", "http://localhost/v1/chat/completions")

CASES = [
    (openai.APITimeoutError(request=_REQUEST), llm_client.LLMTimeoutError),
    (openai.APIConnectionError(request=_REQUEST), llm_client.LLMConnectionError),
    (openai.APIError("boom", request=_REQUEST, body=None), llm_client.LLMResponseError),
]


def _fake_client(exc):
    async def create(**_kwargs):
        raise exc

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


def _patch(monkeypatch, exc):
    monkeypatch.setattr(llm_client, "get_client", lambda: _fake_client(exc))


@pytest.mark.parametrize("exc, expected", CASES)
def test_chat_complete_raises(monkeypatch, exc, expected):
    _patch(monkeypatch, exc)
    with pytest.raises(expected) as info:
        asyncio.run(llm_client.chat_complete("m", "s", "u"))
    assert info.value.user_message


@pytest.mark.parametrize("exc, expected", CASES)
def test_chat_complete_json_raises(monkeypatch, exc, expected):
    _patch(monkeypatch, exc)
    with pytest.raises(expected):
        asyncio.run(llm_client.chat_complete_json("m", "s", "u"))


@pytest.mark.parametrize("exc, expected", CASES)
def test_chat_complete_stream_raises(monkeypatch, exc, expected):
    _patch(monkeypatch, exc)

    async def consume():
        return [chunk async for chunk in llm_client.chat_complete_stream("m", "s", "u")]

    with pytest.raises(expected):
        asyncio.run(consume())


def test_empty_response_raises(monkeypatch):
    async def create(**_kwargs):
        message = SimpleNamespace(content="")
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    fake = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr(llm_client, "get_client", lambda: fake)
    with pytest.raises(llm_client.LLMResponseError):
        asyncio.run(llm_client.chat_complete("m", "s", "u"))


def test_route_query_falls_back_on_llm_error(monkeypatch):
    _patch(monkeypatch, openai.APITimeoutError(request=_REQUEST))
    schemas = [{
        "table_name": "f_sales_0001",
        "filename": "sales.xlsx",
        "sheet": "Foglio1",
        "row_count": 10,
        "_col_names": ["client", "amount"],
        "_col_types": {"client": "text", "amount": "numeric"},
    }]
    assert asyncio.run(fa.route_query("totale vendite", schemas)) == []
