"""The tools and intents of the loaded plugins."""

import logging
from collections.abc import Callable, Mapping, Sequence
from importlib.metadata import entry_points
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from openassistant.contracts import (
    Examples,
    Intent,
    Panel,
    Plugin,
    PluginContext,
    PluginFactory,
    Tool,
    ToolError,
)

logger = logging.getLogger(__name__)


class ToolRegistry:
    """Holds the plugins and runs their tools."""

    def __init__(self) -> None:
        self._plugins: list[Plugin] = []
        self._tools: dict[str, Tool] = {}
        self._intents: list[Intent] = []
        self._examples: list[Examples] = []
        self._panels: dict[str, Panel] = {}

    def add_plugin(self, plugin: Plugin) -> None:
        """Register a plugin, or raise ValueError and leave the registry unchanged."""
        tools: dict[str, Tool] = {}
        for tool in plugin.tools:
            if tool.name in self._tools or tool.name in tools:
                raise ValueError(f"Plugin {plugin.name}: tool {tool.name} is already registered")
            tools[tool.name] = tool
        named = [item.tool for item in plugin.intents] + [item.tool for item in plugin.examples]
        for name in named:
            if name not in tools:
                raise ValueError(
                    f"Plugin {plugin.name}: an intent or example names {name}, "
                    "which is not one of its tools"
                )
        panels: dict[str, Panel] = {}
        for panel in plugin.panels:
            if panel.name in self._panels or panel.name in panels:
                raise ValueError(f"Plugin {plugin.name}: panel {panel.name} is already registered")
            panels[panel.name] = panel
        self._plugins.append(plugin)
        self._tools.update(tools)
        self._intents.extend(plugin.intents)
        self._examples.extend(plugin.examples)
        self._panels.update(panels)

    @property
    def intents(self) -> tuple[Intent, ...]:
        return tuple(self._intents)

    @property
    def examples(self) -> tuple[Examples, ...]:
        return tuple(self._examples)

    @property
    def panels(self) -> tuple[Panel, ...]:
        return tuple(self._panels.values())

    def schemas(self) -> list[dict[str, Any]]:
        """Describe the tools in the function-calling format of the LLM."""
        return [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.args_model.model_json_schema(),
                },
            }
            for tool in self._tools.values()
        ]

    def is_slow(self, name: str) -> bool:
        tool = self._tools.get(name)
        return tool is not None and tool.slow

    def is_evidence(self, name: str) -> bool:
        tool = self._tools.get(name)
        return tool is not None and tool.evidence

    def call(self, name: str, arguments: Mapping[str, Any]) -> str:
        """Run a tool. Every failure raises ToolError with a speakable message."""
        tool = self._tools.get(name)
        if tool is None:
            raise ToolError(f"There is no tool called {name}.")
        try:
            try:
                args = tool.args_model.model_validate(dict(arguments))
            except ValidationError as error:
                details = "; ".join(
                    f"{'.'.join(str(part) for part in item['loc'])}: {item['msg']}"
                    for item in error.errors()
                )
                raise ToolError(f"Invalid arguments for {name}: {details}") from error
            return tool.handler(args)
        except ToolError:
            raise
        except Exception as error:
            logger.exception("Tool %s failed", name)
            raise ToolError(f"Something went wrong with {name}.") from error

    def close(self) -> None:
        for plugin in self._plugins:
            try:
                plugin.close()
            except Exception:
                logger.exception("Could not close plugin %s", plugin.name)


def load_plugins(
    enabled: Sequence[str],
    settings: Mapping[str, Mapping[str, Any]],
    announce: Callable[[str], None],
    data_dir: Path,
) -> ToolRegistry:
    """Build a registry from the enabled entry points. A plugin that fails to start is skipped."""
    available = {entry.name: entry for entry in entry_points(group="openassistant.plugins")}
    unknown = [name for name in enabled if name not in available]
    if unknown:
        raise ValueError(
            f"Unknown plugins: {', '.join(unknown)}. "
            f"Available plugins: {', '.join(sorted(available))}"
        )
    registry = ToolRegistry()
    for name in enabled:
        try:
            factory: PluginFactory = available[name].load()
            context = PluginContext(announce, data_dir, settings.get(name, {}))
            plugin = factory(context)
        except Exception:
            logger.exception("Could not load plugin %s", name)
            continue
        registry.add_plugin(plugin)
    return registry
