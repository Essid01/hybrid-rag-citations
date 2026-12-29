"""Structured LLM calls behind a common interface, with an optional response cache."""

import json
from typing import Protocol, TypeVar

from pydantic import BaseModel

from hybrid_rag.cache import DiskCache, cache_key

Response = TypeVar("Response", bound=BaseModel)
# Thinking cannot be turned off on recent models and counts towards this limit.
MAX_TOKENS = 8000


class LLMError(RuntimeError):
    """The model could not produce a usable response."""


class Usage(BaseModel):
    calls: int = 0
    cached_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(
            **{name: getattr(self, name) + getattr(other, name) for name in Usage.model_fields}
        )


class LLMClient(Protocol):
    def structured(
        self, response_model: type[Response], *, system: str, prompt: str, model: str
    ) -> tuple[Response, Usage]: ...


class AnthropicLLMClient:
    """Claude through the official SDK and instructor.

    `JSON_SCHEMA` mode uses native structured outputs. Instructor's tool mode forces
    `tool_choice`, which recent models reject. No `temperature`: they reject it too.
    """

    def __init__(self, api_key: str | None = None) -> None:
        import anthropic
        import instructor

        self._client = instructor.from_anthropic(
            anthropic.Anthropic(api_key=api_key), mode=instructor.Mode.JSON_SCHEMA
        )

    def structured(
        self, response_model: type[Response], *, system: str, prompt: str, model: str
    ) -> tuple[Response, Usage]:
        try:
            result, completion = self._client.messages.create_with_completion(
                model=model,
                max_tokens=MAX_TOKENS,
                system=system,
                messages=[{"role": "user", "content": prompt}],
                response_model=response_model,
                max_retries=1,
            )
        except Exception as error:  # SDK, validation and instructor retry errors
            raise LLMError(f"{type(error).__name__}: {error}") from error
        if completion.stop_reason != "end_turn":
            raise LLMError(f"Unusable response: stop_reason={completion.stop_reason}")
        usage = Usage(
            calls=1,
            input_tokens=completion.usage.input_tokens,
            output_tokens=completion.usage.output_tokens,
        )
        return result, usage


class CachedLLMClient:
    """Replay identical requests from disk. This is what makes evaluations reproducible."""

    def __init__(self, inner: LLMClient, cache: DiskCache) -> None:
        self._inner = inner
        self._cache = cache

    def structured(
        self, response_model: type[Response], *, system: str, prompt: str, model: str
    ) -> tuple[Response, Usage]:
        key = cache_key(
            kind="llm",
            model=model,
            system=system,
            prompt=prompt,
            schema=response_model.model_json_schema(),
            max_tokens=MAX_TOKENS,
        )
        stored = self._cache.get(key)
        if stored is not None:
            entry = json.loads(stored)
            # Report the tokens the answer originally cost, but no new call.
            usage = Usage.model_validate(entry["usage"])
            usage = usage.model_copy(update={"calls": 0, "cached_calls": usage.calls})
            return response_model.model_validate(entry["response"]), usage
        result, usage = self._inner.structured(
            response_model, system=system, prompt=prompt, model=model
        )
        entry = {"response": result.model_dump(mode="json"), "usage": usage.model_dump()}
        self._cache.set(key, json.dumps(entry).encode())
        return result, usage
