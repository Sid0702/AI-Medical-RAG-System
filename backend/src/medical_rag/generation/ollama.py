"""Local language model behind a small interface, so another one can replace it."""

from collections.abc import Sequence
from typing import Any, Protocol, TypedDict

import httpx

CONTEXT_TOKENS = 4096  # room for five passages, a reply and one retry
MAX_OUTPUT_TOKENS = 700


class Message(TypedDict):
    role: str
    content: str


class LanguageModelError(RuntimeError):
    """The model could not be reached or did not finish. The message holds no question text."""


class LanguageModel(Protocol):
    def complete_json(self, messages: Sequence[Message], schema: dict[str, Any]) -> str:
        """Return text that should match the JSON schema. Callers must still validate it."""
        ...


class OllamaModel:
    def __init__(
        self,
        base_url: str,
        model: str,
        timeout_seconds: float,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._model = model
        self._client = httpx.Client(
            base_url=base_url,
            timeout=httpx.Timeout(timeout_seconds, connect=5),
            transport=transport,
        )

    def is_ready(self) -> bool:
        """Whether Ollama runs and has the model."""
        try:
            response = self._client.get("/api/tags", timeout=3)
            response.raise_for_status()
            names = {item["name"] for item in response.json()["models"]}
        except (httpx.HTTPError, KeyError, TypeError, ValueError):
            return False
        return self._model in names or f"{self._model}:latest" in names

    def complete_json(self, messages: Sequence[Message], schema: dict[str, Any]) -> str:
        body = {
            "model": self._model,
            "messages": list(messages),
            # Qwen3 needs both: with only one of them its hidden reasoning uses up the output.
            "format": schema,
            "think": False,
            "stream": False,
            "options": {
                "temperature": 0,
                "seed": 7,
                "num_ctx": CONTEXT_TOKENS,
                "num_predict": MAX_OUTPUT_TOKENS,
            },
        }
        try:
            response = self._client.post("/api/chat", json=body)
            response.raise_for_status()
            data = response.json()
            if data.get("done_reason") == "length":
                raise LanguageModelError("The model ran out of output space")
            return str(data["message"]["content"])
        except httpx.HTTPStatusError as error:
            raise LanguageModelError(f"Ollama returned {error.response.status_code}") from error
        except httpx.TimeoutException as error:
            raise LanguageModelError("Ollama took too long") from error
        except httpx.HTTPError as error:
            raise LanguageModelError("Ollama is not reachable") from error
        except (KeyError, TypeError, ValueError) as error:
            raise LanguageModelError("Ollama sent an unexpected reply") from error
