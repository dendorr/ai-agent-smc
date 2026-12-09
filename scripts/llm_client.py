"""Shared LLM client helpers.

This module centralizes OpenAI-compatible client configuration for all agents.
It supports local and production backends such as Ollama, vLLM, and SGLang.
"""

import logging
import os
import sys
from typing import AsyncIterator, Optional

from openai import APIConnectionError, APIError, APITimeoutError, AsyncOpenAI

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.config import (  # noqa: E402
    LLM_API_KEY,
    LLM_BASE_URL,
    LLM_DISABLE_THINKING,
    LLM_ROUTING_TIMEOUT_SECONDS,
    LLM_TIMEOUT_SECONDS,
)

logger = logging.getLogger("llm_client")

# Extra kwargs for text chat calls; see LLM_DISABLE_THINKING in config.
_THINKING_KWARGS = {"reasoning_effort": "none"} if LLM_DISABLE_THINKING else {}

class LLMError(Exception):
    """Base error for LLM calls. user_message is safe to show to end users."""

    user_message = "Errore del modello."


class LLMTimeoutError(LLMError):
    user_message = "Timeout — prova una domanda più specifica."


class LLMConnectionError(LLMError):
    user_message = "Errore di connessione al modello LLM."


class LLMResponseError(LLMError):
    """API error, or an empty / malformed response."""

    user_message = "Errore del modello: risposta non valida."


def _to_llm_error(exc: Exception, label: str, model: str) -> LLMError:
    """Log an exception from the OpenAI client and map it to an LLMError."""
    if isinstance(exc, LLMError):
        return exc
    # APITimeoutError subclasses APIConnectionError: check it first.
    if isinstance(exc, APITimeoutError):
        logger.warning("%s timeout (%s)", label, model)
        return LLMTimeoutError(str(exc))
    if isinstance(exc, APIConnectionError):
        logger.error("%s connection failed (%s): %s", label, model, exc)
        return LLMConnectionError(str(exc))
    if isinstance(exc, APIError):
        logger.error("%s API error (%s): %s", label, model, exc)
        return LLMResponseError(str(exc))
    logger.error("Unexpected %s error (%s): %s", label, model, exc, exc_info=True)
    return LLMResponseError(str(exc))


_client: Optional[AsyncOpenAI] = None


def get_client() -> AsyncOpenAI:
    """Return the shared AsyncOpenAI client, creating it lazily."""
    global _client

    if _client is None:
        _client = AsyncOpenAI(
            base_url=LLM_BASE_URL,
            api_key=LLM_API_KEY,
            timeout=LLM_TIMEOUT_SECONDS,
            max_retries=1,
        )
        logger.info("Initialized async LLM client: %s", LLM_BASE_URL)

    return _client


async def chat_complete(
    model: str,
    system: str,
    user: str,
    temperature: float = 0.2,
    max_tokens: Optional[int] = None,
    timeout: Optional[float] = None,
) -> str:
    """Generate a full non-streaming chat completion.

    Raises LLMError on timeout, connection failure, API error or empty response.
    """
    client = get_client()

    try:
        response = await client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout if timeout is not None else LLM_TIMEOUT_SECONDS,
            **_THINKING_KWARGS,
        )
        content = response.choices[0].message.content
        if not content:
            raise LLMResponseError(f"empty response from {model}")
        return content
    except Exception as exc:
        raise _to_llm_error(exc, "LLM", model) from exc


async def chat_complete_stream(
    model: str,
    system: str,
    user: str,
    temperature: float = 0.2,
    max_tokens: Optional[int] = None,
) -> AsyncIterator[str]:
    """Generate a streaming chat completion.

    This is used by the /v1/chat/completions endpoint when stream=True. Raises
    LLMError during iteration on failure.
    """
    client = get_client()

    try:
        stream = await client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
            stream=True,
            timeout=LLM_TIMEOUT_SECONDS,
            **_THINKING_KWARGS,
        )

        async for chunk in stream:
            try:
                delta = chunk.choices[0].delta
                content = getattr(delta, "content", None)
                if content:
                    yield content
            except (IndexError, AttributeError):
                continue
    except Exception as exc:
        raise _to_llm_error(exc, "Streaming LLM", model) from exc


async def chat_complete_json(
    model: str,
    system: str,
    user: str,
    temperature: float = 0.0,
    timeout: Optional[float] = None,
) -> str:
    """Generate JSON-oriented chat output for routing tasks.

    The default timeout is shorter than the standard chat helper. The function
    does not force response_format={"type": "json_object"} because some Ollama
    models do not support it consistently; callers should still parse output
    defensively.
    """
    return await chat_complete(
        model=model,
        system=system,
        user=user,
        temperature=temperature,
        timeout=timeout if timeout is not None else LLM_ROUTING_TIMEOUT_SECONDS,
    )


async def close_client() -> None:
    """Close the shared client during server shutdown."""
    global _client

    if _client is not None:
        try:
            await _client.close()
        except Exception:
            pass
        _client = None

