"""LLM access for routing, text-to-SQL and answer generation.

Two providers are supported through their official SDKs: Anthropic
(``claude-opus-5`` by default, with adaptive thinking and server-side refusal
fallbacks) and OpenAI. Both expose the same two operations:

* :meth:`generate` – multimodal completion from context blocks (text + base64
  images), used for the final answer, with :meth:`stream` yielding the same
  answer incrementally for server-sent events;
* :meth:`parse` – schema-constrained structured output, used by the router and
  the SQL generator so their results are validated Pydantic objects rather than
  hand-parsed JSON.

With no credentials configured the factory returns ``None`` and the pipeline
degrades: rule-based routing, and retrieved evidence returned without generation.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import AsyncIterator, Sequence
from typing import Any, Protocol, TypeVar, runtime_checkable

from pydantic import BaseModel, ValidationError

from app.core.config import Settings, get_settings
from app.core.logging import get_logger

logger = get_logger(__name__)

TModel = TypeVar("TModel", bound=BaseModel)

DEFAULT_ANTHROPIC_MODEL = "claude-opus-5"
# Server-side refusal fallback: on a policy decline the API re-runs the request on a fallback model.
ANTHROPIC_FALLBACK_BETA = "server-side-fallback-2026-07-01"


class LLMError(Exception):
    """The provider call failed."""


class LLMUnavailableError(LLMError):
    """No provider is configured, or the configuration is incomplete."""


class LLMRefusalError(LLMError):
    """The model declined to answer."""


@runtime_checkable
class LLMClient(Protocol):
    provider: str
    model: str

    async def generate(self, *, system: str, blocks: Sequence[dict[str, Any]], max_tokens: int | None = None) -> str:
        """Free-form answer from multimodal content blocks."""
        ...

    def stream(
        self, *, system: str, blocks: Sequence[dict[str, Any]], max_tokens: int | None = None
    ) -> AsyncIterator[str]:
        """Same answer as :meth:`generate`, yielded incrementally."""
        ...

    async def parse(self, *, system: str, prompt: str, schema: type[TModel]) -> TModel:
        """Structured output validated against ``schema``."""
        ...


class AnthropicLLMClient:
    provider = "anthropic"

    def __init__(self, settings: Settings | None = None, *, client: Any | None = None) -> None:
        self._settings = settings or get_settings()
        self.model = self._settings.LLM_MODEL or DEFAULT_ANTHROPIC_MODEL
        self._client = client or self._build_client()

    def _build_client(self) -> Any:
        from anthropic import AsyncAnthropic

        key = self._settings.ANTHROPIC_API_KEY
        return AsyncAnthropic(
            api_key=key.get_secret_value() if key else None, timeout=self._settings.LLM_TIMEOUT_SECONDS
        )

    def _request(self, system: str, blocks: Sequence[dict[str, Any]], max_tokens: int | None) -> dict[str, Any]:
        request: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens or self._settings.LLM_MAX_TOKENS,
            "system": system,
            "messages": [{"role": "user", "content": list(blocks)}],
            "betas": [ANTHROPIC_FALLBACK_BETA],
            "fallbacks": "default",
        }
        if self._settings.LLM_THINKING:
            request["thinking"] = {"type": "adaptive"}
        return request

    async def generate(self, *, system: str, blocks: Sequence[dict[str, Any]], max_tokens: int | None = None) -> str:
        from anthropic import AnthropicError

        try:
            message = await self._client.beta.messages.create(**self._request(system, blocks, max_tokens))
        except AnthropicError as exc:
            raise LLMError(f"anthropic generation failed: {exc}") from exc

        _check_refusal(getattr(message, "stop_reason", None), getattr(message, "stop_details", None))
        text = "\n".join(block.text for block in message.content if getattr(block, "type", None) == "text")
        if not text.strip():
            raise LLMError("anthropic returned no text content")
        return text.strip()

    async def stream(
        self, *, system: str, blocks: Sequence[dict[str, Any]], max_tokens: int | None = None
    ) -> AsyncIterator[str]:
        from anthropic import AnthropicError

        try:
            async with self._client.beta.messages.stream(**self._request(system, blocks, max_tokens)) as stream:
                async for text in stream.text_stream:
                    yield text
                final = await stream.get_final_message()
        except AnthropicError as exc:
            raise LLMError(f"anthropic streaming failed: {exc}") from exc
        _check_refusal(getattr(final, "stop_reason", None), getattr(final, "stop_details", None))

    async def parse(self, *, system: str, prompt: str, schema: type[TModel]) -> TModel:
        from anthropic import AnthropicError


        try:
            response = await self._client.messages.parse(
                model=self.model,
                max_tokens=self._settings.LLM_STRUCTURED_MAX_TOKENS,
                system=system,
                messages=[{"role": "user", "content": prompt}],
                output_format=schema,
            )
        except AnthropicError as exc:
            raise LLMError(f"anthropic structured output failed: {exc}") from exc
        parsed = response.parsed_output
        if parsed is None:
            raise LLMError(f"anthropic returned no {schema.__name__}")
        return parsed


class OpenAILLMClient:
    """OpenAI, or any OpenAI-compatible server — including a local Ollama model.

    With ``OPENAI_BASE_URL`` set the client assumes a local, text-only model: content is
    sent as plain strings rather than block lists, images are dropped with a note, and
    structured output falls back to asking for JSON when the server cannot enforce a schema.
    """

    provider = "openai"

    def __init__(self, settings: Settings | None = None, *, client: Any | None = None) -> None:
        self._settings = settings or get_settings()
        if not self._settings.LLM_MODEL:
            raise LLMUnavailableError(
                "set LLM_MODEL to the model to use (e.g. gpt-4o-mini, or qwen2.5:7b for a local server)"
            )
        self.model = self._settings.LLM_MODEL
        self._base_url = self._settings.OPENAI_BASE_URL
        self._client = client or self._build_client()

    @property
    def is_local(self) -> bool:
        return bool(self._base_url)

    def _build_client(self) -> Any:
        from openai import AsyncOpenAI

        key = self._settings.OPENAI_API_KEY
        # Local servers ignore the key but the SDK insists on one.
        api_key = key.get_secret_value() if key else ("local" if self._base_url else None)
        return AsyncOpenAI(api_key=api_key, base_url=self._base_url, timeout=self._settings.LLM_TIMEOUT_SECONDS)

    def _messages(self, system: str, blocks: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        if not self.is_local:
            return [{"role": "system", "content": system}, {"role": "user", "content": list(blocks)}]
        text = "\n\n".join(str(block.get("text", "")) for block in blocks if block.get("type") == "text")
        images = sum(1 for block in blocks if block.get("type") == "image_url")
        if images:
            text += f"\n\n[{images} image(s) not shown: this local model reads text only]"
        return [{"role": "system", "content": system}, {"role": "user", "content": text}]

    async def generate(self, *, system: str, blocks: Sequence[dict[str, Any]], max_tokens: int | None = None) -> str:
        from openai import OpenAIError

        try:
            response = await self._client.chat.completions.create(
                model=self.model,
                max_completion_tokens=max_tokens or self._settings.LLM_MAX_TOKENS,
                messages=self._messages(system, blocks),
            )
        except OpenAIError as exc:
            raise LLMError(f"openai generation failed: {exc}") from exc
        choice = response.choices[0]
        if getattr(choice, "finish_reason", None) == "content_filter":
            raise LLMRefusalError("model declined to answer (content_filter)")
        text = (choice.message.content or "").strip()
        if not text:
            raise LLMError("openai returned no text content")
        return text

    async def stream(
        self, *, system: str, blocks: Sequence[dict[str, Any]], max_tokens: int | None = None
    ) -> AsyncIterator[str]:
        from openai import OpenAIError

        try:
            stream = await self._client.chat.completions.create(
                model=self.model,
                max_completion_tokens=max_tokens or self._settings.LLM_MAX_TOKENS,
                messages=self._messages(system, blocks),
                stream=True,
            )
            async for chunk in stream:
                if not chunk.choices:
                    continue
                choice = chunk.choices[0]
                if getattr(choice, "finish_reason", None) == "content_filter":
                    raise LLMRefusalError("model declined to answer (content_filter)")
                delta = getattr(choice.delta, "content", None)
                if delta:
                    yield delta
        except OpenAIError as exc:
            raise LLMError(f"openai streaming failed: {exc}") from exc

    async def parse(self, *, system: str, prompt: str, schema: type[TModel]) -> TModel:
        from openai import OpenAIError

        try:
            response = await self._client.chat.completions.parse(
                model=self.model,
                max_completion_tokens=self._settings.LLM_STRUCTURED_MAX_TOKENS,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                response_format=schema,
            )
        except OpenAIError as exc:
            if not self.is_local:
                raise LLMError(f"openai structured output failed: {exc}") from exc
            # Many local servers cannot enforce a JSON schema; ask for JSON and validate it here.
            logger.info("schema-constrained output unsupported; asking for JSON", extra={"error": str(exc)})
            return await self._parse_as_json(system=system, prompt=prompt, schema=schema)
        parsed = response.choices[0].message.parsed
        if parsed is None:
            if self.is_local:
                return await self._parse_as_json(system=system, prompt=prompt, schema=schema)
            raise LLMError(f"openai returned no {schema.__name__}")
        return parsed

    async def _parse_as_json(self, *, system: str, prompt: str, schema: type[TModel]) -> TModel:
        from openai import OpenAIError

        instructions = (
            f"{system}\n\nReply with JSON only — no prose, no code fences — matching this schema:\n"
            f"{json.dumps(schema.model_json_schema())}"
        )
        try:
            response = await self._client.chat.completions.create(
                model=self.model,
                max_completion_tokens=self._settings.LLM_STRUCTURED_MAX_TOKENS,
                messages=[{"role": "system", "content": instructions}, {"role": "user", "content": prompt}],
            )
        except OpenAIError as exc:
            raise LLMError(f"local model request failed: {exc}") from exc
        text = (response.choices[0].message.content or "").strip()
        try:
            return schema.model_validate_json(_json_object(text))
        except (ValidationError, ValueError) as exc:
            raise LLMError(f"the local model did not return valid {schema.__name__} JSON: {text[:200]}") from exc


def _json_object(text: str) -> str:
    """Pull the JSON object out of a reply that may be fenced or wrapped in prose."""
    fenced = re.search(r"```(?:json)?\s*(.+?)```", text, re.DOTALL)
    candidate = fenced.group(1).strip() if fenced else text
    start, end = candidate.find("{"), candidate.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("no JSON object found")
    return candidate[start : end + 1]


def _check_refusal(stop_reason: str | None, stop_details: Any) -> None:
    if stop_reason == "refusal":
        raise LLMRefusalError(f"model declined to answer ({getattr(stop_details, 'category', 'unspecified')})")


def build_llm_client(settings: Settings | None = None) -> LLMClient | None:
    """Build the configured client, or ``None`` when no provider is available."""
    settings = settings or get_settings()
    provider = settings.LLM_PROVIDER
    if provider == "none":
        return None
    if provider == "auto":
        if settings.ANTHROPIC_API_KEY or os.environ.get("ANTHROPIC_API_KEY"):
            provider = "anthropic"
        elif settings.OPENAI_API_KEY or os.environ.get("OPENAI_API_KEY"):
            provider = "openai"
        else:
            logger.info("no LLM credentials found; routing falls back to rules and generation is disabled")
            return None
    client: LLMClient = AnthropicLLMClient(settings) if provider == "anthropic" else OpenAILLMClient(settings)
    logger.info("llm configured", extra={"provider": client.provider, "model": client.model})
    return client
