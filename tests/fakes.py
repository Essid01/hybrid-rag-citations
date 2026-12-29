"""A scripted LLM: tests never call a real model."""

from collections.abc import Callable
from typing import Any

from pydantic import BaseModel

from hybrid_rag.llm.client import Usage


class FakeLLM:
    def __init__(self, respond: Callable[[type[BaseModel], str, str], dict[str, Any]]) -> None:
        self._respond = respond
        self.calls: list[tuple[str, str, str]] = []

    def structured(self, response_model, *, system: str, prompt: str, model: str):
        self.calls.append((response_model.__name__, system, prompt))
        payload = self._respond(response_model, system, prompt)
        return response_model.model_validate(payload), Usage(
            calls=1, input_tokens=100, output_tokens=10
        )
