import logging
import re
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

import openassistant.registry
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
from openassistant.registry import ToolRegistry, load_plugins


class EchoArgs(BaseModel):
    text: str
    times: int = 1


def echo(args: EchoArgs) -> str:
    return args.text * args.times


def make_tool(
    name: str = "echo", handler: Callable[[Any], str] = echo, *, slow: bool = False
) -> Tool:
    return Tool(name, f"The {name} tool", EchoArgs, handler, slow)


def make_intent(tool: str) -> Intent:
    return Intent(tool, re.compile(tool), lambda match: {})


def make_examples(tool: str) -> Examples:
    return Examples(tool, (f"do {tool}",), lambda utterance: {})


def make_panel(name: str) -> Panel:
    return Panel(name, name.title(), "list", lambda: {"items": []})


def test_intents_keep_registration_order() -> None:
    registry = ToolRegistry()
    first, second, third = make_intent("a"), make_intent("b"), make_intent("b")
    registry.add_plugin(Plugin("one", (make_tool("a"),), (first,)))
    registry.add_plugin(Plugin("two", (make_tool("b"),), (second, third)))
    assert registry.intents == (first, second, third)


def test_examples_keep_registration_order() -> None:
    registry = ToolRegistry()
    first, second = make_examples("a"), make_examples("b")
    registry.add_plugin(Plugin("one", (make_tool("a"),), examples=(first,)))
    registry.add_plugin(Plugin("two", (make_tool("b"),), examples=(second,)))
    assert registry.examples == (first, second)


def test_panels_keep_registration_order() -> None:
    registry = ToolRegistry()
    first, second, third = make_panel("b"), make_panel("a"), make_panel("c")
    registry.add_plugin(Plugin("one", (), panels=(first,)))
    registry.add_plugin(Plugin("two", (), panels=(second, third)))
    assert registry.panels == (first, second, third)


def test_is_evidence() -> None:
    registry = ToolRegistry()
    source = Tool("source", "Source", EchoArgs, echo, evidence=True)
    registry.add_plugin(Plugin("p", (make_tool("a"), source)))
    assert registry.is_evidence("source")
    assert not registry.is_evidence("a")
    assert not registry.is_evidence("missing")


@pytest.mark.parametrize(
    "plugin",
    [
        Plugin("taken", (make_tool("new"), make_tool("echo"))),
        Plugin("twice", (make_tool("new"), make_tool("new"))),
        Plugin("foreign", (make_tool("new"),), (make_intent("new"), make_intent("echo"))),
        Plugin("example", (make_tool("new"),), examples=(make_examples("echo"),)),
        Plugin("panel", (make_tool("new"),), panels=(make_panel("new"), make_panel("base"))),
        Plugin("panels", (make_tool("new"),), panels=(make_panel("new"), make_panel("new"))),
    ],
)
def test_rejected_plugin_changes_nothing(plugin: Plugin) -> None:
    closed: list[str] = []
    registry = ToolRegistry()
    base = make_panel("base")
    registry.add_plugin(Plugin("base", (make_tool(),), panels=(base,)))
    schemas = registry.schemas()
    rejected = replace(plugin, close=lambda: closed.append("x"))
    with pytest.raises(ValueError):
        registry.add_plugin(rejected)
    registry.close()
    assert registry.schemas() == schemas
    assert registry.intents == ()
    assert registry.examples == ()
    assert registry.panels == (base,)
    assert closed == []


def test_schemas() -> None:
    registry = ToolRegistry()
    registry.add_plugin(Plugin("p", (make_tool(),)))
    assert registry.schemas() == [
        {
            "type": "function",
            "function": {
                "name": "echo",
                "description": "The echo tool",
                "parameters": EchoArgs.model_json_schema(),
            },
        }
    ]


def test_is_slow() -> None:
    registry = ToolRegistry()
    registry.add_plugin(Plugin("p", (make_tool("fast"), make_tool("slow", slow=True))))
    assert registry.is_slow("slow")
    assert not registry.is_slow("fast")
    assert not registry.is_slow("unknown")


def test_call_validates_and_runs_the_handler() -> None:
    registry = ToolRegistry()
    registry.add_plugin(Plugin("p", (make_tool(),)))
    assert registry.call("echo", {"text": "ab", "times": "2"}) == "abab"


def test_call_unknown_tool() -> None:
    with pytest.raises(ToolError, match=r"^There is no tool called nope\.$"):
        ToolRegistry().call("nope", {})


def test_call_invalid_arguments() -> None:
    registry = ToolRegistry()
    registry.add_plugin(Plugin("p", (make_tool(),)))
    with pytest.raises(ToolError) as caught:
        registry.call("echo", {"times": "many"})
    assert str(caught.value) == (
        "Invalid arguments for echo: text: Field required; "
        "times: Input should be a valid integer, unable to parse string as an integer"
    )


def test_call_passes_tool_error_through() -> None:
    error = ToolError("No network.")

    def fail(args: EchoArgs) -> str:
        raise error

    registry = ToolRegistry()
    registry.add_plugin(Plugin("p", (make_tool(handler=fail),)))
    with pytest.raises(ToolError) as caught:
        registry.call("echo", {"text": "a"})
    assert caught.value is error


def test_call_logs_other_exceptions(caplog: pytest.LogCaptureFixture) -> None:
    def fail(args: EchoArgs) -> str:
        raise RuntimeError("boom")

    registry = ToolRegistry()
    registry.add_plugin(Plugin("p", (make_tool(handler=fail),)))
    with pytest.raises(ToolError, match=r"^Something went wrong with echo\.$"):
        registry.call("echo", {"text": "a"})
    assert caplog.records[0].levelno == logging.ERROR
    assert caplog.records[0].exc_info is not None


def test_close_continues_after_a_failure(caplog: pytest.LogCaptureFixture) -> None:
    closed: list[str] = []

    def fail() -> None:
        raise RuntimeError("boom")

    registry = ToolRegistry()
    registry.add_plugin(Plugin("bad", (), close=fail))
    registry.add_plugin(Plugin("good", (), close=lambda: closed.append("good")))
    registry.close()
    assert closed == ["good"]
    assert "bad" in caplog.text


class FakeEntryPoint:
    def __init__(self, name: str, factory: PluginFactory | Exception) -> None:
        self.name = name
        self._factory = factory

    def load(self) -> PluginFactory:
        if isinstance(self._factory, Exception):
            raise self._factory
        return self._factory


def fake_entry_points(monkeypatch: pytest.MonkeyPatch, *entries: FakeEntryPoint) -> None:
    def fake(*, group: str) -> tuple[FakeEntryPoint, ...]:
        assert group == "openassistant.plugins"
        return entries

    monkeypatch.setattr(openassistant.registry, "entry_points", fake)


def factory_for(tool: str, contexts: list[PluginContext]) -> PluginFactory:
    def create(context: PluginContext) -> Plugin:
        contexts.append(context)
        return Plugin(tool, (make_tool(tool),), (make_intent(tool),))

    return create


def test_load_plugins_loads_enabled_ones_with_context(monkeypatch: pytest.MonkeyPatch) -> None:
    contexts: list[PluginContext] = []
    fake_entry_points(
        monkeypatch,
        FakeEntryPoint("a", factory_for("a", contexts)),
        FakeEntryPoint("b", factory_for("b", contexts)),
        FakeEntryPoint("off", RuntimeError("must not load")),
    )
    said: list[str] = []
    registry = load_plugins(["b", "a"], {"a": {"key": 1}}, said.append, Path("data"))
    assert [intent.tool for intent in registry.intents] == ["b", "a"]
    assert [context.settings for context in contexts] == [{}, {"key": 1}]
    assert [context.data_dir for context in contexts] == [Path("data")] * 2
    contexts[0].announce("hello")
    assert said == ["hello"]


def test_load_plugins_rejects_unknown_names(monkeypatch: pytest.MonkeyPatch) -> None:
    contexts: list[PluginContext] = []
    fake_entry_points(
        monkeypatch,
        FakeEntryPoint("b", factory_for("b", contexts)),
        FakeEntryPoint("a", factory_for("a", contexts)),
    )
    with pytest.raises(ValueError, match=r"Unknown plugins: nope\. Available plugins: a, b"):
        load_plugins(["a", "nope"], {}, print, Path())
    assert contexts == []


@pytest.mark.parametrize("fails_on_load", [True, False])
def test_load_plugins_skips_a_broken_plugin(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, fails_on_load: bool
) -> None:
    def create(context: PluginContext) -> Plugin:
        raise RuntimeError("boom")

    fake_entry_points(
        monkeypatch,
        FakeEntryPoint("broken", ImportError("boom") if fails_on_load else create),
        FakeEntryPoint("a", factory_for("a", [])),
    )
    registry = load_plugins(["broken", "a"], {}, print, Path())
    assert [intent.tool for intent in registry.intents] == ["a"]
    assert "broken" in caplog.text
    assert caplog.records[0].exc_info is not None


def test_load_plugins_does_not_catch_registration_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_entry_points(
        monkeypatch,
        FakeEntryPoint("a", factory_for("same", [])),
        FakeEntryPoint("b", factory_for("same", [])),
    )
    with pytest.raises(ValueError, match="already registered"):
        load_plugins(["a", "b"], {}, print, Path())
