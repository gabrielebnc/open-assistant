import re
from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from openassist.contracts import PluginContext, ToolError
from openassist.intents import IntentRouter
from openassist.plugins.clock import build_plugin, create_plugin
from openassist.registry import ToolRegistry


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
    "phrase", ["what time is it in Tokyo", "what time is it when the show starts"]
)
def test_other_questions_go_to_the_llm(registry: ToolRegistry, phrase: str) -> None:
    assert IntentRouter(registry).respond(phrase) is None


@pytest.mark.parametrize(
    ("zone", "place"), [("Asia/Tokyo", "Tokyo"), ("America/New_York", "New York")]
)
def test_time_in_a_zone(registry: ToolRegistry, zone: str, place: str) -> None:
    reply = registry.call("get_time", {"timezone": zone})
    assert reply == f"It's 3:05 AM on Saturday in {place}."


@pytest.mark.parametrize("zone", ["Mars/Olympus", "../etc/passwd"])
def test_unknown_zone(registry: ToolRegistry, zone: str) -> None:
    with pytest.raises(ToolError, match="^I don't know that time zone.$"):
        registry.call("get_time", {"timezone": zone})


@pytest.mark.parametrize(("hour", "expected"), [(0, "12:00 AM"), (12, "12:00 PM")])
def test_midnight_and_noon(hour: int, expected: str) -> None:
    registry = ToolRegistry()
    registry.add_plugin(build_plugin(lambda zone: datetime(2026, 12, 25, hour)))
    assert registry.call("get_time", {}) == f"It's {expected}."


def test_create_plugin_uses_the_real_clock() -> None:
    registry = ToolRegistry()
    registry.add_plugin(create_plugin(PluginContext(announce=lambda text: None)))
    assert re.fullmatch(r"It's \d{1,2}:\d\d [AP]M\.", registry.call("get_time", {}))
