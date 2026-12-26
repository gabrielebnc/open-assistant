import re
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from openassistant.contracts import PluginContext, ToolError
from openassistant.intents import IntentRouter
from openassistant.plugins.clock import build_plugin, create_plugin
from openassistant.registry import ToolRegistry


def fake_now(zone: ZoneInfo | None) -> datetime:
    if zone is None:
        return datetime(2026, 12, 25, 15, 5)
    return datetime(2026, 12, 26, 3, 5, tzinfo=zone)


@pytest.fixture
def registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.add_plugin(build_plugin(fake_now))
    return registry


@pytest.mark.parametrize(
    "phrase",
    [
        "What time is it?",
        "Do you know what time it is?",
        "What's the time?",
        "What is the current time?",
        "Tell me the time, please.",
        "Time is it!",
    ],
)
def test_time_phrases(registry: ToolRegistry, phrase: str) -> None:
    assert IntentRouter(registry).respond(phrase) == "It's 3:05 PM."


@pytest.mark.parametrize(
    "phrase",
    [
        "What's the date?",
        "What is today's date?",
        "What's the date today?",
        "What day is it?",
        "What day is today?",
        "What day is it today?",
    ],
)
def test_date_phrases(registry: ToolRegistry, phrase: str) -> None:
    assert IntentRouter(registry).respond(phrase) == "Today is Friday, December 25, 2026."


@pytest.mark.parametrize(
    "phrase",
    [
        "what time is it in Japan",
        "what time is it in San Juan",
        "what time is it in tokyo and rome",
        "what time is it when the show starts",
    ],
)
def test_other_questions_go_to_the_llm(registry: ToolRegistry, phrase: str) -> None:
    assert IntentRouter(registry).respond(phrase) is None


@pytest.mark.parametrize(
    ("phrase", "place"),
    [
        ("What time is it in Tokyo?", "Tokyo"),
        ("what's the time in New York", "New York"),
        ("current time in london", "London"),
        ("do you know what time it is in Rome", "Rome"),
    ],
)
def test_time_in_a_city(registry: ToolRegistry, phrase: str, place: str) -> None:
    reply = IntentRouter(registry).respond(phrase)
    assert reply == f"It's 3:05 AM on Saturday in {place}."


@pytest.mark.parametrize("tool", ["get_time", "get_date"])
@pytest.mark.parametrize(
    ("utterance", "arguments"),
    [
        ("got the time", {}),
        ("check the time for me", {}),
        ("what month are we in", {}),
        ("time over in rome", None),
        ("what time is it there", None),
        ("what time was it an hour ago", None),
        ("is today a holiday", None),
        ("do i have time", None),
        ("what will the date be tomorrow", None),
    ],
)
def test_example_arguments(
    registry: ToolRegistry, tool: str, utterance: str, arguments: dict[str, str] | None
) -> None:
    examples = {item.tool: item for item in registry.examples}
    assert examples[tool].build_args(utterance) == arguments


@pytest.mark.parametrize(
    ("zone", "place"), [("Asia/Tokyo", "Tokyo"), ("America/New_York", "New York")]
)
def test_time_in_a_zone(registry: ToolRegistry, zone: str, place: str) -> None:
    reply = registry.call("get_time_in_place", {"timezone": zone})
    assert reply == f"It's 3:05 AM on Saturday in {place}."


@pytest.mark.parametrize("zone", ["Mars/Olympus", "../etc/passwd"])
def test_unknown_zone(registry: ToolRegistry, zone: str) -> None:
    with pytest.raises(ToolError, match="^I don't know that time zone.$"):
        registry.call("get_time_in_place", {"timezone": zone})


@pytest.mark.parametrize(("hour", "expected"), [(0, "12:00 AM"), (12, "12:00 PM")])
def test_midnight_and_noon(hour: int, expected: str) -> None:
    registry = ToolRegistry()
    registry.add_plugin(build_plugin(lambda zone: datetime(2026, 12, 25, hour)))
    assert registry.call("get_time", {}) == f"It's {expected}."


def test_panel(registry: ToolRegistry) -> None:
    [panel] = registry.panels
    assert (panel.name, panel.title, panel.kind) == ("clock", "Time", "clock")
    now = panel.read()["now"]
    # The offset is the local one of the machine that runs the test.
    assert now == fake_now(None).astimezone().isoformat(timespec="seconds")
    assert re.fullmatch(r"2026-12-25T15:05:00[+-]\d\d:\d\d", now)


def test_create_plugin_uses_the_real_clock() -> None:
    registry = ToolRegistry()
    registry.add_plugin(create_plugin(PluginContext(announce=lambda text: None, data_dir=Path())))
    assert re.fullmatch(r"It's \d{1,2}:\d\d [AP]M\.", registry.call("get_time", {}))
