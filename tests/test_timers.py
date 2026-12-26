from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import pytest

from openassistant.contracts import PluginContext, ToolError
from openassistant.intents import IntentRouter
from openassistant.plugins import clock, timers
from openassistant.plugins.durations import format_duration, parse_duration, split_duration
from openassistant.registry import ToolRegistry


class FakeTimer:
    def __init__(self, interval: float, function: Callable[[], None]) -> None:
        self.interval = interval
        self.function = function
        self.daemon = False
        self.started = False
        self.cancelled = False

    def start(self) -> None:
        self.started = True

    def cancel(self) -> None:
        self.cancelled = True


class Harness:
    def __init__(self) -> None:
        self.now = 1000.1
        self.timers: list[FakeTimer] = []
        self.announced: list[str] = []
        service = timers.TimerService(self.announced.append, lambda: self.now, self._make_timer)
        self.registry = ToolRegistry()
        self.registry.add_plugin(timers.build_plugin(service))
        self.registry.add_plugin(clock.build_plugin(lambda zone: datetime(2026, 12, 25)))
        self.router = IntentRouter(self.registry)

    def _make_timer(self, interval: float, function: Callable[[], None]) -> FakeTimer:
        timer = FakeTimer(interval, function)
        self.timers.append(timer)
        return timer

    def say(self, text: str) -> str | None:
        return self.router.respond(text)


@pytest.fixture
def harness() -> Harness:
    return Harness()


@pytest.mark.parametrize(
    ("phrase", "seconds", "reply"),
    [
        ("Set a timer for 10 minutes.", 600, "Timer set for 10 minutes."),
        ("Set a timer for 10 minutes for the pasta", 600, "Pasta timer set for 10 minutes."),
        (
            "set a pasta timer for an hour and a half",
            5400,
            "Pasta timer set for 1 hour and 30 minutes.",
        ),
        ("Set a 10-minute timer", 600, "Timer set for 10 minutes."),
        ("start a five minute timer for my eggs", 300, "Eggs timer set for 5 minutes."),
        ("timer 5 minutes", 300, "Timer set for 5 minutes."),
    ],
)
def test_set_phrases(harness: Harness, phrase: str, seconds: int, reply: str) -> None:
    assert harness.say(phrase) == reply
    [timer] = harness.timers
    assert timer.interval == seconds
    assert timer.started
    assert timer.daemon


@pytest.mark.parametrize(
    "phrase",
    [
        "set a timer",
        "set a timer for 10 minutes and tell me a joke",
        "set a timer for when the match starts",
        "what time is it when the show starts",
    ],
)
def test_phrases_for_the_llm(harness: Harness, phrase: str) -> None:
    assert harness.say(phrase) is None
    assert harness.timers == []


@pytest.mark.parametrize(
    ("phrase", "reply"),
    [
        ("set a timer for 0 minutes", None),
        ("set a timer for 25 hours", "Timers can be at most 24 hours long."),
    ],
)
def test_unusable_durations(harness: Harness, phrase: str, reply: str | None) -> None:
    assert harness.say(phrase) == reply
    assert harness.timers == []


def test_zero_duration_from_the_llm(harness: Harness) -> None:
    with pytest.raises(ToolError, match="^A timer needs a duration.$"):
        harness.registry.call("set_timer", {"hours": 0, "minutes": 0, "seconds": 0})


@pytest.mark.parametrize(
    "arguments",
    [{"minutes": 1, "seconds": 0}, {"hours": 0, "minutes": -1, "seconds": 90}],
)
def test_invalid_arguments(harness: Harness, arguments: dict[str, int]) -> None:
    with pytest.raises(ToolError, match="^Invalid arguments for set_timer"):
        harness.registry.call("set_timer", arguments)


def test_twenty_four_hours_is_allowed(harness: Harness) -> None:
    assert harness.say("set a timer for 24 hours") == "Timer set for 24 hours."


def test_finished_timers_are_announced_once(harness: Harness) -> None:
    harness.say("set a timer for 10 minutes")
    harness.say("set a pasta timer for 5 minutes")
    for timer in harness.timers:
        timer.function()
        timer.function()
    assert harness.announced == ["Your timer for 10 minutes is done.", "Timer done: pasta."]
    assert harness.say("list timers") == "You have no timers running."


@pytest.mark.parametrize(
    "phrase",
    [
        "how long is left",
        "How much time do I have left on my timer?",
        "how long remaining on the timers",
        "what timers do I have",
        "which timers are running",
        "list my timers",
        "how long is left on it",
        "how much time is left on it",
    ],
)
def test_list_phrases(harness: Harness, phrase: str) -> None:
    assert harness.say(phrase) == "You have no timers running."


def test_list_is_soonest_first_and_rounds_up(harness: Harness) -> None:
    harness.say("set a timer for 10 minutes")
    harness.say("set a pasta timer for 3 minutes")
    assert harness.say("list timers") == (
        "Your pasta timer has 3 minutes left. Your timer has 10 minutes left."
    )
    harness.now += 0.5
    assert harness.say("list timers") == (
        "Your pasta timer has 3 minutes left. Your timer has 10 minutes left."
    )
    harness.now += 60
    assert harness.say("list timers") == (
        "Your pasta timer has 2 minutes left. Your timer has 9 minutes left."
    )


@pytest.mark.parametrize("phrase", ["cancel the timer", "stop all timers", "clear my pasta timer"])
def test_cancel_with_no_timers(harness: Harness, phrase: str) -> None:
    assert harness.say(phrase) == "You have no timers running."


@pytest.mark.parametrize(
    ("setup", "reply"),
    [
        ("set a timer for 5 minutes", "Timer cancelled."),
        ("set a pasta timer for 5 minutes", "Pasta timer cancelled."),
    ],
)
def test_cancel_the_only_timer(harness: Harness, setup: str, reply: str) -> None:
    harness.say(setup)
    assert harness.say("cancel the timer") == reply
    [timer] = harness.timers
    assert timer.cancelled
    timer.function()
    assert harness.announced == []
    assert harness.say("list timers") == "You have no timers running."


def test_cancel_by_label(harness: Harness) -> None:
    harness.say("set a pasta timer for 10 minutes")
    harness.say("set a pasta timer for 5 minutes")
    harness.say("set a timer for 1 minute")
    assert harness.say("cancel the timer") == (
        "You have 3 timers running. Tell me which one to cancel, or say cancel all timers."
    )
    assert harness.say("delete the egg timer") == "I can't find the egg timer."
    assert harness.registry.call("cancel_timer", {"label": "PASTA"}) == "Pasta timer cancelled."
    assert [timer.cancelled for timer in harness.timers] == [False, True, False]


@pytest.mark.parametrize(
    "phrase",
    [
        "cancel the ten minute timer",
        "Cancel the 10-minute timer.",
        "cancel a timer",
        "cancel this timer",
    ],
)
def test_cancel_phrases_for_one_timer(harness: Harness, phrase: str) -> None:
    harness.say("set a timer for 10 minutes")
    assert harness.say(phrase) == "Timer cancelled."
    [timer] = harness.timers
    assert timer.cancelled


@pytest.mark.parametrize(
    ("duration", "phrase"),
    [
        ("30 seconds", "cancel the 30 second timer"),
        ("90 minutes", "cancel the 1 hour and 30 minute timer"),
    ],
)
def test_cancel_by_duration_with_second_or_and(
    harness: Harness, duration: str, phrase: str
) -> None:
    harness.say(f"set a timer for {duration}")
    harness.say("set a timer for 10 minutes")
    assert harness.say(phrase) == "Timer cancelled."
    assert [timer.cancelled for timer in harness.timers] == [True, False]


@pytest.mark.parametrize("phrase", ["cancel my timers", "cancel the timers"])
def test_cancel_plural_phrases(harness: Harness, phrase: str) -> None:
    harness.say("set a timer for 10 minutes")
    assert harness.say(phrase) == "All timers cancelled."
    [timer] = harness.timers
    assert timer.cancelled


@pytest.mark.parametrize(
    "phrase",
    ["cancel the first timer", "cancel every timer", "stop the music and set a timer"],
)
def test_cancel_phrases_for_the_llm(harness: Harness, phrase: str) -> None:
    harness.say("set a timer for 10 minutes")
    assert harness.say(phrase) is None
    [timer] = harness.timers
    assert not timer.cancelled


@pytest.mark.parametrize(
    ("phrase", "reply"),
    [
        ("set another timer for 5 minutes", "Timer set for 5 minutes."),
        ("set a new timer for 5 minutes", "Timer set for 5 minutes."),
        ("set my pasta timer for 5 minutes", "Pasta timer set for 5 minutes."),
    ],
)
def test_more_set_phrases(harness: Harness, phrase: str, reply: str) -> None:
    assert harness.say(phrase) == reply
    [timer] = harness.timers
    assert timer.interval == 300


@pytest.mark.parametrize(
    "phrase",
    [
        "set a timer for 10 minutes for tea and tell me a joke",
        "set a second timer for 5 minutes",
    ],
)
def test_set_phrases_that_are_not_a_name(harness: Harness, phrase: str) -> None:
    assert harness.say(phrase) is None
    assert harness.timers == []


@pytest.mark.parametrize(
    ("label", "cancelled"),
    [
        ("5-minute timer", [True, False]),
        ("oven", [True, False]),
        ("10 minute", [False, True]),
    ],
)
def test_cancel_by_duration_or_part_of_the_name(
    harness: Harness, label: str, cancelled: list[bool]
) -> None:
    harness.registry.call(
        "set_timer", {"hours": 0, "minutes": 5, "seconds": 0, "label": "check oven"}
    )
    harness.say("set a timer for 10 minutes")
    harness.registry.call("cancel_timer", {"label": label})
    assert [timer.cancelled for timer in harness.timers] == cancelled


def test_cancel_prefers_the_name_to_the_duration(harness: Harness) -> None:
    harness.say("set a timer for 5 minutes")
    harness.registry.call(
        "set_timer", {"hours": 0, "minutes": 10, "seconds": 0, "label": "5 minute"}
    )
    harness.registry.call("cancel_timer", {"label": "5 minute"})
    assert [timer.cancelled for timer in harness.timers] == [False, True]


def test_cancel_the_timer_from_the_llm(harness: Harness) -> None:
    harness.say("set a timer for 5 minutes")
    assert harness.registry.call("cancel_timer", {"label": "the timer"}) == "Timer cancelled."


@pytest.mark.parametrize("phrase", ["cancel all timers", "stop all of my timers"])
def test_cancel_all(harness: Harness, phrase: str) -> None:
    harness.say("set a pasta timer for 10 minutes")
    harness.say("set a timer for 1 minute")
    assert harness.say(phrase) == "All timers cancelled."
    assert all(timer.cancelled for timer in harness.timers)
    assert harness.say("list timers") == "You have no timers running."


def test_close_cancels_all(harness: Harness) -> None:
    harness.say("set a timer for 1 minute")
    harness.registry.close()
    [timer] = harness.timers
    assert timer.cancelled
    timer.function()
    assert harness.announced == []


def test_announce_may_use_the_service() -> None:
    replies: list[str] = []
    created: list[FakeTimer] = []

    def make_timer(interval: float, function: Callable[[], None]) -> FakeTimer:
        created.append(FakeTimer(interval, function))
        return created[-1]

    service = timers.TimerService(
        lambda text: replies.append(service.list_timers(timers.ListTimersArgs())),
        lambda: 0.0,
        make_timer,
    )
    service.set_timer(timers.SetTimerArgs(hours=0, minutes=1, seconds=0))
    created[0].function()
    assert replies == ["You have no timers running."]


def test_panel(harness: Harness) -> None:
    panel = next(panel for panel in harness.registry.panels if panel.name == "timers")
    assert (panel.title, panel.kind) == ("Timers", "timers")
    assert panel.read() == {"timers": []}
    harness.say("set a timer for 10 minutes for the pasta")
    harness.say("set a timer for 5 minutes")
    assert panel.read() == {
        "timers": [
            {"label": "", "seconds": 300, "seconds_left": 300},
            {"label": "pasta", "seconds": 600, "seconds_left": 600},
        ]
    }
    harness.now += 100.5
    assert panel.read() == {
        "timers": [
            {"label": "", "seconds": 300, "seconds_left": 200},
            {"label": "pasta", "seconds": 600, "seconds_left": 500},
        ]
    }


def test_create_plugin() -> None:
    plugin = timers.create_plugin(PluginContext(announce=lambda text: None, data_dir=Path()))
    assert [tool.name for tool in plugin.tools] == ["set_timer", "list_timers", "cancel_timer"]
    plugin.close()


@pytest.mark.parametrize(
    ("tool", "utterance", "arguments"),
    [
        ("set_timer", "remind me in 20 minutes", (0, 20, 0, "")),
        ("set_timer", "wake me up in half an hour", (0, 30, 0, "")),
        ("set_timer", "count down 1 minute and 30 seconds", (0, 1, 30, "")),
        ("set_timer", "add a 10 minute timer for the rice", (0, 10, 0, "rice")),
        ("set_timer", "set a tea timer 4 minutes", (0, 4, 0, "tea")),
        ("set_timer", "i want a new timer 5 min", (0, 5, 0, "")),
        ("set_timer", "set a timer", None),
        ("set_timer", "wake me up at 7", None),
        ("set_timer", "remind me in 20 minutes to call marco", None),
        ("set_timer", "one timer for 5 minutes and one for 10 minutes", None),
        ("set_timer", "5 minutes and then tell me a joke", None),
        ("set_timer", "don't set a timer for 5 minutes", None),
        ("set_timer", "put 8 minutes on the clock", (0, 8, 0, "")),
        ("set_timer", "can we do a 20 second timer", (0, 0, 20, "")),
        ("set_timer", "give me a 5 minute recipe", None),
        ("set_timer", "make it 5 minutes longer", None),
        ("set_timer", "add 5 minutes", None),
        ("set_timer", "give me 5 minutes", None),
        ("set_timer", "is 10 minutes enough for pasta", None),
        ("set_timer", "how do i set a timer for 5 minutes", None),
        ("set_timer", "i already set a timer for 5 minutes", None),
        ("set_timer", "remind me about the meeting in 20 minutes", None),
        ("cancel_timer", "forget the timer", {"label": ""}),
        ("cancel_timer", "kill the pasta timer", {"label": "pasta"}),
        ("cancel_timer", "get rid of all my timers", {"all_timers": True}),
        ("cancel_timer", "remove every timer", {"all_timers": True}),
        ("cancel_timer", "drop the 10 minute timer", None),
        ("cancel_timer", "drop the ten minute timer", None),
        ("cancel_timer", "drop the green tea timer", None),
        ("cancel_timer", "kill the last timer", None),
        ("cancel_timer", "turn the timer off", {"label": ""}),
        ("cancel_timer", "turn off the timer for the pasta", {"label": "pasta"}),
        ("cancel_timer", "i don't need that timer any more", {"label": ""}),
        ("cancel_timer", "never mind the timer", {"label": ""}),
        ("cancel_timer", "please don't cancel the timer", None),
        ("cancel_timer", "don't turn off the timer", None),
        ("cancel_timer", "don't you dare stop the timer", None),
        ("cancel_timer", "i don't want you to stop the timer", None),
        ("cancel_timer", "never cancel my timers", None),
        ("cancel_timer", "cancel all timers except the pasta timer", None),
        ("cancel_timer", "cancel all timers but the pasta one", None),
        ("cancel_timer", "cancel all but the pasta timer", None),
        ("cancel_timer", "kill all my pasta timers", None),
        ("cancel_timer", "turn off the timer when it rings", None),
        ("cancel_timer", "delete the timer app", None),
        ("cancel_timer", "reset the timer", None),
        ("cancel_timer", "mute my timers", None),
        ("cancel_timer", "should i cancel the timer", None),
        ("cancel_timer", "dont turn off the timer", None),
        ("cancel_timer", "you shouldn't cancel the timer", None),
        ("cancel_timer", "i can't stop the timer", None),
        ("cancel_timer", "leave the timer", None),
        ("cancel_timer", "leave all my timers", None),
        ("cancel_timer", "dont cancel my timers", None),
        ("cancel_timer", "replace the timer", None),
        ("cancel_timer", "bring back the timer", None),
        ("cancel_timer", "turn down the timer", None),
        ("cancel_timer", "turn on the timer", None),
        ("cancel_timer", "i stopped the timer", None),
        ("cancel_timer", "i don't need a new timer", None),
        ("cancel_timer", "let's cancel the timer", {"label": ""}),
        ("cancel_timer", "i no longer need the timer", {"label": ""}),
        ("cancel_timer", "turn my timers off", {"all_timers": True}),
        ("cancel_timer", "shut down the timer", {"label": ""}),
        ("cancel_timer", "switch the pasta timer off", {"label": "pasta"}),
        ("cancel_timer", "i don't want the timer off", None),
        ("cancel_timer", "i don't want my timers off", None),
        ("cancel_timer", "i don't want the pasta timer off", None),
        ("cancel_timer", "i no longer want the timer off", None),
        ("cancel_timer", "i no longer need every timer", None),
        ("cancel_timer", "i don't want the timer", {"label": ""}),
        ("cancel_timer", "i no longer need my timers", {"all_timers": True}),
        ("cancel_timer", "forget it", None),
        ("list_timers", "check the timer", {}),
        ("list_timers", "how much longer", None),
    ],
)
def test_example_arguments(harness: Harness, tool: str, utterance: str, arguments: object) -> None:
    examples = {item.tool: item for item in harness.registry.examples}
    result = examples[tool].build_args(utterance)
    if isinstance(arguments, tuple):
        arguments = dict(zip(("hours", "minutes", "seconds", "label"), arguments, strict=True))
    assert result == arguments


def test_time_left_is_about_a_running_timer(harness: Harness) -> None:
    examples = {item.tool: item for item in harness.registry.examples}
    harness.say("set a timer for 10 minutes")
    assert examples["list_timers"].build_args("how much longer") == {}
    assert examples["list_timers"].build_args("how long was the timer") is None


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("give me ten minutes on the clock", (600, "give me", "on the clock")),
        ("1 hour 30 minutes", (5400, "", "")),
        ("wait an hour and a half please", (5400, "wait", "please")),
        ("tell me a story", None),
        ("a minute ago you said 5 minutes", None),
    ],
)
def test_split_duration(text: str, expected: tuple[int, str, str] | None) -> None:
    assert split_duration(text) == expected


@pytest.mark.parametrize(
    ("text", "seconds"),
    [
        ("5 min", 300),
        ("2 hrs 10 mins", 7800),
        ("30 sec", 30),
        ("half an hour", 1800),
        ("ninety seconds", 90),
        ("twenty five minutes", 1500),
        ("2 and a half minutes", 150),
        ("1.5 hours", 5400),
        ("1 hour 5 minutes 3 seconds", 3903),
        ("sixteen minutes", 960),
        ("0 minutes", None),
        ("10", None),
        ("10 minutes ago", None),
    ],
)
def test_parse_duration(text: str, seconds: int | None) -> None:
    assert parse_duration(text) == seconds


@pytest.mark.parametrize(
    ("seconds", "text"),
    [
        (5400, "1 hour and 30 minutes"),
        (3903, "1 hour, 5 minutes and 3 seconds"),
        (1, "1 second"),
        (0, "0 seconds"),
    ],
)
def test_format_duration(seconds: int, text: str) -> None:
    assert format_duration(seconds) == text
