"""Composition of the text side of the assistant."""

import logging
from collections.abc import Callable, Sequence
from pathlib import Path
from types import TracebackType
from typing import Self

from openassist.assistant import Assistant
from openassist.claude.connector import ClaudeConnector
from openassist.claude.tier import SYSTEM_PROMPT, ClaudeTier
from openassist.config import Config
from openassist.contracts import Panel, Responder
from openassist.display.conversation import Conversation
from openassist.display.server import DisplayServer
from openassist.intents import IntentRouter
from openassist.light.encoder import SentenceEncoder, light_model_is_ready
from openassist.light.router import LightRouter
from openassist.llm.agent import LLMAgent
from openassist.llm.client import ChatClient
from openassist.registry import ToolRegistry, load_plugins

logger = logging.getLogger(__name__)


def light_model_dir(config: Config) -> Path:
    return config.data_dir / "light"


class App:
    """A composed assistant. Leaving the context closes its plugins and its language models."""

    def __init__(
        self,
        assistant: Assistant,
        registry: ToolRegistry,
        client: ChatClient,
        display: DisplayServer | None = None,
        claude: ClaudeConnector | None = None,
    ) -> None:
        self.assistant = assistant
        self.registry = registry
        self.display = display
        self._client = client
        self._claude = claude

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        try:
            if self.display:
                self.display.close()
            if self._claude:
                self._claude.close()
            self.registry.close()
        finally:
            self._client.close()


def _serve_panels(config: Config, panels: Sequence[Panel]) -> DisplayServer | None:
    """Start the server for displays. The assistant also works without it."""
    if config.display.mode == "off":
        return None
    try:
        return DisplayServer(panels, config.display.port)
    except OSError as error:
        logger.warning(
            "No display: port %d cannot be used (%s). Is the assistant already running?",
            config.display.port,
            error,
        )
        return None


def build_app(
    config: Config,
    *,
    announce: Callable[[str], None],
    on_slow_tool: Callable[[], None],
    panels: Sequence[Panel] = (),
) -> App:
    """Load the enabled plugins and connect the tiers to them.

    `panels` are shown after those of the plugins and the conversation.
    """
    conversation = Conversation()

    def announce_and_show(text: str) -> None:
        conversation.add("assistant", text)
        announce(text)

    registry = load_plugins(
        config.enabled_plugins, config.plugin_settings, announce_and_show, config.data_dir
    )
    client = ChatClient(config.llm)
    agent = LLMAgent(
        client,
        registry,
        history_seconds=config.llm.history_seconds,
        on_slow_tool=on_slow_tool,
    )
    tiers: list[Responder] = [IntentRouter(registry, agent.remember)]
    if config.light.enabled and registry.examples:
        directory = light_model_dir(config)
        if light_model_is_ready(directory):
            encoder = SentenceEncoder(directory)
            tiers.append(
                LightRouter(
                    registry,
                    encoder.encode,
                    threshold=config.light.threshold,
                    on_answer=agent.remember,
                )
            )
        else:
            logger.warning("The light model is missing or damaged. Run: openassist setup")
    claude = None
    if config.claude.enabled:
        claude = ClaudeConnector(config.claude, SYSTEM_PROMPT)
        tiers.append(
            ClaudeTier(claude, agent, on_notice=lambda text: conversation.add("assistant", text))
        )
    else:
        tiers.append(agent)
    assistant = Assistant(tiers, conversation.add)
    display = _serve_panels(config, [*registry.panels, conversation.panel(), *panels])
    return App(assistant, registry, client, display, claude)
