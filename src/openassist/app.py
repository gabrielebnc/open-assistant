"""Composition of the text side of the assistant."""

from collections.abc import Callable
from types import TracebackType
from typing import Self

from openassist.assistant import Assistant
from openassist.config import Config
from openassist.intents import IntentRouter
from openassist.llm.agent import LLMAgent
from openassist.llm.client import ChatClient
from openassist.registry import ToolRegistry, load_plugins


class App:
    """A composed assistant. Leaving the context closes its plugins and its chat client."""

    def __init__(self, assistant: Assistant, registry: ToolRegistry, client: ChatClient) -> None:
        self.assistant = assistant
        self.registry = registry
        self._client = client

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        try:
            self.registry.close()
        finally:
            self._client.close()


def build_app(
    config: Config, *, announce: Callable[[str], None], on_slow_tool: Callable[[], None]
) -> App:
    """Load the enabled plugins and connect both tiers to them."""
    registry = load_plugins(config.enabled_plugins, config.plugin_settings, announce)
    client = ChatClient(config.llm)
    agent = LLMAgent(
        client,
        registry,
        history_seconds=config.llm.history_seconds,
        on_slow_tool=on_slow_tool,
    )
    return App(Assistant([IntentRouter(registry), agent]), registry, client)
