"""Text generation providers. The platform does not host LLM weights. It fronts a provider,
versions the configuration (model id, system prompt, temperature) and checks every answer.
"""

from __future__ import annotations

import itertools
import os
from typing import Any, Protocol

import httpx


class Provider(Protocol):
    async def generate(self, prompt: str, *, temperature: float = 0.0, max_tokens: int = 512) -> str: ...

    async def aclose(self) -> None: ...


class MockProvider:
    """Deterministic provider for tests and demos.

    `mock_responses` maps a substring of the prompt to a reply. A list of replies is cycled,
    which lets tests simulate a model that changes its answer between samples.
    """

    def __init__(self, config: dict[str, Any]) -> None:
        self._default = config.get("mock_default", "I do not know.")
        self._responses = {
            key: itertools.cycle(value if isinstance(value, list) else [value])
            for key, value in (config.get("mock_responses") or {}).items()
        }

    async def generate(self, prompt: str, *, temperature: float = 0.0, max_tokens: int = 512) -> str:
        for key, replies in self._responses.items():
            if key.lower() in prompt.lower():
                return next(replies)
        return self._default

    async def aclose(self) -> None:
        return None


class OpenAICompatibleProvider:
    """Any server that implements POST {base_url}/chat/completions.

    The API key is read from the environment variable named in `api_key_env`. The key itself
    is never written to the database.
    """

    def __init__(self, config: dict[str, Any]) -> None:
        self._model = config["model"]
        self._system_prompt = config.get("system_prompt")
        headers = {}
        key = os.getenv(config.get("api_key_env") or "")
        if key:
            headers["Authorization"] = f"Bearer {key}"
        self._client = httpx.AsyncClient(
            base_url=config["base_url"].rstrip("/"), headers=headers, timeout=config.get("timeout_s", 60)
        )

    async def generate(self, prompt: str, *, temperature: float = 0.0, max_tokens: int = 512) -> str:
        messages = []
        if self._system_prompt:
            messages.append({"role": "system", "content": self._system_prompt})
        messages.append({"role": "user", "content": prompt})
        response = await self._client.post(
            "/chat/completions",
            json={
                "model": self._model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            },
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]

    async def aclose(self) -> None:
        await self._client.aclose()


def build_provider(config: dict[str, Any]) -> Provider:
    kind = config.get("provider")
    if kind == "mock":
        return MockProvider(config)
    if kind == "openai_compatible":
        return OpenAICompatibleProvider(config)
    raise ValueError(f"unknown provider '{kind}'")


def build_prompt(question: str, contexts: list[str]) -> str:
    if not contexts:
        return question
    context = "\n".join(f"[{i + 1}] {c}" for i, c in enumerate(contexts))
    return (
        "Answer the question using only the context below. "
        "If the context does not contain the answer, say you do not know.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}"
    )
