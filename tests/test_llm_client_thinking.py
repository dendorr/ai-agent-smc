"""LLM_DISABLE_THINKING: chat calls must send reasoning_effort="none" to the backend."""

import asyncio
import os
import sys
from types import SimpleNamespace

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))

import llm_client  # noqa: E402


def _capture(monkeypatch):
    calls = []

    async def create(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))])

    fake = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr(llm_client, "get_client", lambda: fake)
    return calls


def test_reasoning_effort_none_sent(monkeypatch):
    monkeypatch.setattr(llm_client, "_THINKING_KWARGS", {"reasoning_effort": "none"})
    calls = _capture(monkeypatch)
    asyncio.run(llm_client.chat_complete("m", "s", "u"))
    asyncio.run(llm_client.chat_complete_json("m", "s", "u"))
    assert [c.get("reasoning_effort") for c in calls] == ["none", "none"]


def test_flag_off_sends_nothing(monkeypatch):
    monkeypatch.setattr(llm_client, "_THINKING_KWARGS", {})
    calls = _capture(monkeypatch)
    asyncio.run(llm_client.chat_complete("m", "s", "u"))
    assert "reasoning_effort" not in calls[0]


def test_default_is_disabled():
    assert llm_client.LLM_DISABLE_THINKING is True or os.environ.get("LLM_DISABLE_THINKING")
    assert llm_client._THINKING_KWARGS == ({"reasoning_effort": "none"} if llm_client.LLM_DISABLE_THINKING else {})
