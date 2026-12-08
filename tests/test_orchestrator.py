"""Tests for scripts/orchestrator_agent.py: fake agents, mocked LLM."""

import asyncio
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
import orchestrator_agent as oa  # noqa: E402

NOTICE = "Lavori di rifacimento copertura. CPV 45261000-4. Importo a base d'asta € 500.000,00."


def fake_agent(name):
    async def search(question):
        return f"ctx-{name}"

    async def answer(question, context):
        assert context == f"ctx-{name}"
        return f"answer-{name}"

    async def answer_stream(question, context):
        assert context == f"ctx-{name}"
        yield f"answer-{name}"

    return SimpleNamespace(search=search, answer=answer, answer_stream=answer_stream)


@pytest.fixture
def llm(monkeypatch):
    calls = []

    def set_reply(reply):
        async def fake(model, system, user, **_kwargs):
            calls.append(system)
            return reply
        monkeypatch.setattr(oa, "chat_complete_json", fake)

    monkeypatch.setattr(oa, "AGENTS", {"agent-gare": fake_agent("gare"), "agent-documents": fake_agent("docs")})
    monkeypatch.setattr(oa, "_data_agent", lambda: fake_agent("dati"))
    set_reply('{"route": "documenti"}')
    return SimpleNamespace(calls=calls, set_reply=set_reply)


def run(question):
    context = asyncio.run(oa.search(question))
    return context, asyncio.run(oa.answer(question, context))


def test_notice_precheck_skips_llm(llm):
    context, response = run(NOTICE)
    assert context.startswith("offerta\n") and response == "answer-gare"
    assert llm.calls == []


def test_llm_route_dati(llm):
    llm.set_reply('```json\n{"route": "dati"}\n```')
    context, response = run("Qual è il ribasso mediano in Lombardia nel 2024?")
    assert response == "answer-dati"
    assert "- dati:" in llm.calls[0] and "finanziario" not in llm.calls[0]


@pytest.mark.parametrize("reply", ['{"route": "disegni"}', "non so", '["dati"]'])
def test_invalid_or_unavailable_route_falls_back(llm, reply):
    llm.set_reply(reply)
    assert run("ciao")[1] == "answer-gare"


def test_data_route_unavailable_not_offered(llm, monkeypatch):
    monkeypatch.setattr(oa, "_data_agent", lambda: None)
    llm.set_reply('{"route": "dati"}')
    assert run("statistiche?")[1] == "answer-gare"
    assert "- dati:" not in llm.calls[0]


def test_stream_uses_same_agent(llm):
    async def go():
        context = await oa.search("manuale")
        return [t async for t in oa.answer_stream("manuale", context)]
    assert asyncio.run(go()) == ["answer-docs"]


def test_models_lists_bid_advisor(monkeypatch):
    monkeypatch.setattr(server, "AGENT_API_KEY", "")
    ids = [m["id"] for m in TestClient(server.app).get("/v1/models").json()["data"]]
    assert "bid-advisor" in ids and "agent-gare" in ids
    assert server.AGENTS.get("bid-advisor") is oa and oa.AGENTS is server.AGENTS
