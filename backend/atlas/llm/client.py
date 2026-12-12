"""Provider-agnostic LLM client.

Gemini, Groq, Ollama, OpenRouter, vLLM… all expose an OpenAI-compatible
``/chat/completions`` endpoint, so a single client + config swap gives us
multi-provider support without a heavyweight framework.

Free-tier hygiene: a semaphore bounds concurrency and tenacity retries 429/5xx
with exponential back-off + jitter.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import mimetypes
import re
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tenacity import (
    AsyncRetrying,
    retry_if_exception,
    stop_after_attempt,
    wait_random_exponential,
)

from atlas.config import Settings, get_settings

log = logging.getLogger(__name__)


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    calls: int = 0

    def add(self, other: Usage) -> None:
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens
        self.calls += other.calls


@dataclass
class LLMResult:
    text: str
    usage: Usage = field(default_factory=Usage)


class LLMUnavailable(RuntimeError):
    """Raised when no LLM is configured; callers degrade gracefully."""


def image_part(path: Path) -> dict[str, Any]:
    mime = mimetypes.guess_type(path.name)[0] or "image/png"
    b64 = base64.b64encode(path.read_bytes()).decode()
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}}


def parse_json(text: str) -> dict[str, Any]:
    """Robust JSON extraction: models sometimes wrap JSON in prose or code fences."""
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            pass
    raise ValueError(f"LLM did not return JSON: {text[:200]}")


def _retryable(exc: BaseException) -> bool:
    status = getattr(exc, "status_code", None)
    if status is not None:
        return status == 429 or status >= 500
    return isinstance(exc, (TimeoutError, ConnectionError, asyncio.TimeoutError)) or (
        exc.__class__.__name__ in {"APIConnectionError", "APITimeoutError"}
    )


class LLMClient:
    def __init__(self, settings: Settings | None = None) -> None:
        self.s = settings or get_settings()
        self._sem = asyncio.Semaphore(self.s.llm_max_concurrency)
        self._client = None
        if self.available:
            from openai import AsyncOpenAI

            self._client = AsyncOpenAI(
                api_key=self.s.llm_api_key or "ollama",
                base_url=self.s.resolved_llm_base_url,
                timeout=self.s.llm_timeout_s,
                max_retries=0,  # we own retries (tenacity) so they respect the semaphore
            )

    @property
    def available(self) -> bool:
        if self.s.llm_provider == "fake":
            return False
        return bool(self.s.llm_api_key) or self.s.llm_provider == "ollama"

    def _require(self) -> None:
        if not self._client:
            raise LLMUnavailable(
                "No LLM configured. Set LLM_PROVIDER and LLM_API_KEY (free: Gemini or Groq)."
            )

    async def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        fast: bool = False,
        json_mode: bool = False,
        temperature: float = 0.1,
        max_tokens: int = 1024,
    ) -> LLMResult:
        self._require()
        kwargs: dict[str, Any] = {
            "model": self.s.llm_fast_model if fast else self.s.llm_model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        async for attempt in AsyncRetrying(
            retry=retry_if_exception(_retryable),
            wait=wait_random_exponential(multiplier=1, max=20),
            stop=stop_after_attempt(5),
            reraise=True,
        ):
            with attempt:
                async with self._sem:
                    resp = await self._client.chat.completions.create(**kwargs)
        u = resp.usage
        usage = Usage(
            prompt_tokens=getattr(u, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(u, "completion_tokens", 0) or 0,
            calls=1,
        )
        return LLMResult(text=resp.choices[0].message.content or "", usage=usage)

    async def complete_json(self, messages: list[dict[str, Any]], **kw) -> tuple[dict, Usage]:
        res = await self.complete(messages, json_mode=True, **kw)
        return parse_json(res.text), res.usage

    async def stream(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float = 0.1,
        max_tokens: int = 1024,
        usage_out: Usage | None = None,
    ) -> AsyncIterator[str]:
        self._require()
        async with self._sem:
            stream = None
            async for attempt in AsyncRetrying(
                retry=retry_if_exception(_retryable),
                wait=wait_random_exponential(multiplier=1, max=20),
                stop=stop_after_attempt(5),
                reraise=True,
            ):
                with attempt:
                    stream = await self._client.chat.completions.create(
                        model=self.s.llm_model,
                        messages=messages,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        stream=True,
                        stream_options={"include_usage": True},
                    )
            async for chunk in stream:
                if chunk.choices and chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
                if getattr(chunk, "usage", None) and usage_out is not None:
                    usage_out.prompt_tokens += chunk.usage.prompt_tokens or 0
                    usage_out.completion_tokens += chunk.usage.completion_tokens or 0
            if usage_out is not None:
                usage_out.calls += 1


_llm: LLMClient | None = None


def get_llm() -> LLMClient:
    global _llm
    if _llm is None:
        _llm = LLMClient()
    return _llm
