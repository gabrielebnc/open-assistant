"""Client for an OpenAI-compatible chat completions server."""

from collections.abc import Mapping, Sequence
from typing import Any, TypeGuard

import httpx

from openassistant.config import LLMConfig
from openassistant.contracts import LLMUnavailableError


class ChatClient:
    """Sends chat requests. Every failure raises LLMUnavailableError."""

    def __init__(self, config: LLMConfig, transport: httpx.BaseTransport | None = None) -> None:
        self._config = config
        self._url = f"{config.base_url.rstrip('/')}/chat/completions"
        self._http = httpx.Client(
            timeout=config.timeout_seconds,
            transport=transport,
            trust_env=False,  # a proxy from the environment would see every conversation
        )

    def complete(
        self,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]],
        tool_choice: str = "auto",
    ) -> dict[str, Any]:
        """Return the assistant message of the reply."""
        body: dict[str, Any] = {
            "model": self._config.model,
            "messages": list(messages),
            "temperature": self._config.temperature,
            "max_tokens": self._config.max_tokens,
        }
        if tools:
            body["tools"] = list(tools)
            body["tool_choice"] = tool_choice
        try:
            response = self._http.post(self._url, json=body)
            response.raise_for_status()
            message = response.json()["choices"][0]["message"]
        except (httpx.HTTPError, ValueError, LookupError, TypeError) as error:
            raise LLMUnavailableError(f"The language model request failed: {error}") from error
        if not _is_message(message):
            raise LLMUnavailableError("The language model returned an unexpected message.")
        return message

    def close(self) -> None:
        self._http.close()


def _is_message(message: Any) -> TypeGuard[dict[str, Any]]:
    if not isinstance(message, dict) or not isinstance(message.get("content"), str | None):
        return False
    calls = message.get("tool_calls")
    if calls is None:
        return True
    return isinstance(calls, list) and all(_is_tool_call(call) for call in calls)


def _is_tool_call(call: Any) -> bool:
    if not isinstance(call, dict) or not isinstance(call.get("id"), str):
        return False
    function = call.get("function")
    return (
        isinstance(function, dict)
        and isinstance(function.get("name"), str)
        and isinstance(function.get("arguments"), str)
    )
