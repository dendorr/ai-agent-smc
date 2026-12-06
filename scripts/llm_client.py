"""Shared LLM client helpers.

This module centralizes OpenAI-compatible client configuration for all agents.
It supports local and production backends such as Ollama, vLLM, and SGLang.

Async helpers are used by agents and the FastAPI server. Sync helpers are used
by indexing pipelines that run outside the event loop.
"""

import base64
import logging
import os
import sys
from typing import AsyncIterator, Optional

from openai import APIConnectionError, APIError, APITimeoutError, AsyncOpenAI, OpenAI

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.config import (  # noqa: E402
    LLM_API_KEY,
    LLM_BASE_URL,
    LLM_DISABLE_THINKING,
    LLM_ROUTING_TIMEOUT_SECONDS,
    LLM_TIMEOUT_SECONDS,
    OCR_TIMEOUT_SECONDS,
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
_sync_client: Optional[OpenAI] = None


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


def get_sync_client() -> OpenAI:
    """Return the shared sync OpenAI client, creating it lazily.

    The sync client is used by indexing pipelines such as watcher -> index_file
    -> OCR, where calls run outside the event loop.
    """
    global _sync_client

    if _sync_client is None:
        _sync_client = OpenAI(
            base_url=LLM_BASE_URL,
            api_key=LLM_API_KEY,
            timeout=LLM_TIMEOUT_SECONDS,
            max_retries=1,
        )
        logger.info("Initialized sync LLM client: %s", LLM_BASE_URL)

    return _sync_client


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


def _build_vision_messages(image_bytes: bytes, prompt: str, image_format: str) -> list:
    """Build an OpenAI-compatible vision payload using a base64 data URL."""
    img_b64 = base64.b64encode(image_bytes).decode("utf-8")
    data_url = f"data:image/{image_format};base64,{img_b64}"

    return [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": data_url}},
                {"type": "text", "text": prompt},
            ],
        }
    ]


async def vision_extract(
    model: str,
    image_bytes: bytes,
    prompt: str = "Text Recognition:",
    image_format: str = "png",
    temperature: float = 0.0,
    timeout: Optional[float] = None,
) -> str:
    """Extract text from an image using a vision model.

    Returns an empty string when there is no image or no text. Raises LLMError
    on failure so callers can fall back to another OCR path.
    """
    if not image_bytes:
        return ""

    client = get_client()

    try:
        response = await client.chat.completions.create(
            model=model,
            messages=_build_vision_messages(image_bytes, prompt, image_format),
            temperature=temperature,
            timeout=timeout if timeout is not None else OCR_TIMEOUT_SECONDS,
        )
        return (response.choices[0].message.content or "").strip()
    except Exception as exc:
        raise _to_llm_error(exc, "Async vision", model) from exc


def vision_extract_sync(
    model: str,
    image_bytes: bytes,
    prompt: str = "Text Recognition:",
    image_format: str = "png",
    temperature: float = 0.0,
    timeout: Optional[float] = None,
) -> str:
    """Sync version of vision_extract for indexing pipelines. Raises LLMError."""
    if not image_bytes:
        return ""

    client = get_sync_client()

    try:
        response = client.chat.completions.create(
            model=model,
            messages=_build_vision_messages(image_bytes, prompt, image_format),
            temperature=temperature,
            timeout=timeout if timeout is not None else OCR_TIMEOUT_SECONDS,
        )
        return (response.choices[0].message.content or "").strip()
    except Exception as exc:
        raise _to_llm_error(exc, "Sync vision", model) from exc


async def close_client() -> None:
    """Close shared clients during server shutdown."""
    global _client, _sync_client

    if _client is not None:
        try:
            await _client.close()
        except Exception:
            pass
        _client = None

    if _sync_client is not None:
        try:
            _sync_client.close()
        except Exception:
            pass
        _sync_client = None
