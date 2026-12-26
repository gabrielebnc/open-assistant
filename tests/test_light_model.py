"""The light tier with its real model."""

from datetime import datetime
from pathlib import Path

import pytest

from openassistant.config import Config
from openassistant.intents import IntentRouter
from openassistant.light.encoder import SentenceEncoder, download_light_model
from openassistant.light.router import LightRouter
from openassistant.plugins import clock, timers
from openassistant.registry import ToolRegistry

pytestmark = pytest.mark.models

# Requests that a simple tool answers, in other words than the examples of the plugins.
SIMPLE = {
    "get_time": (
        "Do you have the time?",
        "What's the time right now please",
        "Got the time?",
        "Could you tell me what time it is?",
        "What hour is it?",
        "Tell me what time it is",
        "Any idea what time it is?",
        "Can you give me the current time?",
        "What does the clock say?",
        "Is it late? What's the time?",
        "Time check please",
        "What time have we got?",
    ),
    "get_date": (
        "What's today?",
        "What is today's date and day?",
        "Which day of the week is it?",
        "What month is it?",
        "Tell me the date",
        "What year is it?",
        "What is the day today?",
        "What's the day and date today?",
        "Is it Friday today?",
        "Remind me what day it is",
        "Can you tell me today's date?",
        "Which month are we in?",
    ),
    "list_timers": (
        "How long is left on it?",
        "How much time is left on my pasta timer?",
        "How long until the timer goes off?",
        "Is my timer still running?",
        "Check my timers",
        "When does the timer finish?",
        "How long is left on the timer?",
        "Do I have any timers on?",
        "How long have I got left?",
        "How's my timer doing?",
        "How many minutes are left on the oven timer?",
        "What's left on the timer?",
        "Show me my timers",
        "Are there any timers running?",
        "How much longer on the timer?",
        "Time remaining?",
        "How long is there to go on it?",
        "When will my timer ring?",
    ),
    "set_timer": (
        "Wake me up in half an hour",
        "Count down from 30 seconds",
        "I need a 5 minute timer",
        "Give me ten minutes on the clock",
        "Put on a timer for 15 minutes",
        "Let me know when 3 minutes have passed",
        "Set a timer for 5 min",
        "Timer, 2 hours",
        "Add a 10 minute timer for the rice",
        "Could you time 4 minutes for me?",
        "Buzz me in an hour",
        "Start counting down 90 seconds",
        "Tell me when 25 minutes are up",
        "I want a timer of twelve minutes",
        "Begin a one hour timer",
        "Ping me in ten minutes",
        "Set a tea timer, 4 minutes",
        "New timer, half an hour",
        "Can we do a 20 second timer",
        "Run a timer for two and a half minutes",
    ),
    "cancel_timer": (
        "Turn off the timer",
        "Forget the timer",
        "Kill the pasta timer",
        "Get rid of all my timers",
        "I don't need the timer anymore",
        "Scrap that timer",
        "Never mind the timer",
        "Shut off the egg timer",
        "Remove every timer",
        "End the timer",
        "Drop all timers",
    ),
    "get_time_in_place": (
        "What time is it in Tokyo?",
        "What's the time in New York?",
        "What time is it over in London?",
        "Current time in Los Angeles",
        "What time is it in India?",
    ),
}
# Requests that look similar but that only the LLM can answer.
FOR_THE_LLM = (
    "Who is the prime minister of Italy?",
    "What's the weather in Milan?",
    "How long does it take to boil an egg?",
    "What time does the supermarket close?",
    "When is Easter next year?",
    "How long is the Nile?",
    "What day is Christmas?",
    "What time is the match tonight?",
    "How many minutes are in a day?",
    "Set an alarm for 7 am",
    "Remind me to call Marco tomorrow",
    "Set a timer for 10 minutes and tell me a joke",
    "What's a timer in electronics?",
    "Who invented the clock?",
    "What time did the Titanic sink?",
    "How long has the queen been dead?",
    "Cancel my meeting tomorrow",
    "Stop the music",
    "Turn off the lights",
    "What's the date of the next election?",
    "How much time do I need to roast a chicken?",
    "Is the shop still open?",
    "What day was I born?",
    "What's the news today?",
    "How long until Christmas?",
    "When does the train leave?",
    "And who was it before?",
    "How old is she?",
    "Pause the timer",
    "Add five minutes to the timer",
    "What time should I go to bed?",
    "Write me a poem about time",
    "Delete the last email",
    "What day of the week was July 4, 1976?",
    "Don't set a timer",
    "How long is a marathon?",
    "How tall is Mount Everest?",
    "Will it rain today?",
    "How long should pasta cook?",
    "What time does the sun set today?",
    "When is Mother's Day?",
    "How long is the flight from Milan to New York?",
    "What day does the month end on?",
    "What time is the news on?",
    "How many seconds are in an hour?",
    "Wake me at six thirty",
    "Remind me to buy milk",
    "Set a timer for 5 minutes and one for 10 minutes",
    "What's the best kitchen timer to buy?",
    "Who won the last Champions League?",
    "What time did he die?",
    "How long was he president?",
    "Cancel my subscription",
    "Turn off the oven",
    "Stop talking",
    "What's the date of the moon landing?",
    "How much time is left in the game?",
    "Is the museum open today?",
    "What day is the concert?",
    "What happened today in history?",
    "How long until summer?",
    "When does the bus arrive?",
    "And in Rome?",
    "Where was she born?",
    "Resume my timer",
    "Make the timer two minutes longer",
    "When should I leave for work?",
    "Tell me a story about an old clock",
    "Delete my last message",
    "How long ago was the French Revolution?",
    "Please don't cancel the timer",
    "How long is a football match?",
    "What time zone is Paris in?",
    "What's the time difference between Rome and Tokyo?",
    "How long left until the World Cup?",
    "Is there any time left to file my taxes?",
    "Alert me in 45 minutes to take the bread out",
    "Remind me in 20 minutes to call Marco",
    "What time is it there?",
    "Don't turn off the timer",
    "Please don't kill the timer",
    "Cancel all timers except the pasta timer",
    "Get rid of all timers but the pasta one",
    "Get rid of the ten minute timer",
    "Reset the timer",
    "Give me a 5 minute recipe",
    "Make it 5 minutes longer",
    "How do I set a timer for 5 minutes?",
    "Remind me about the meeting in 20 minutes",
    "Is today a holiday?",
    "Dont turn off the timer",
    "You shouldn't cancel the timer",
    "Leave all my timers",
    "Replace the timer",
    "I don't want the timer off",
    "I don't want my timers off",
    "I don't want the pasta timer off",
)


class IgnoredTimer:
    """Stands in for `threading.Timer`, so that no countdown really runs."""

    def __init__(self, interval: float, function: object) -> None:
        self.daemon = False

    def start(self) -> None:
        pass

    def cancel(self) -> None:
        pass


@pytest.fixture(scope="session")
def tiers() -> tuple[IntentRouter, LightRouter, list[str]]:
    """Both tiers, and the names of the tools they called."""
    directory: Path = Config().data_dir / "light"
    download_light_model(directory)
    called: list[str] = []
    registry = ToolRegistry()
    service = timers.TimerService(lambda text: None, timer_factory=IgnoredTimer)
    registry.add_plugin(timers.build_plugin(service))
    registry.add_plugin(clock.build_plugin(datetime.now))
    registry.call("set_timer", {"hours": 1, "minutes": 0, "seconds": 0})  # one is running
    light = LightRouter(
        registry,
        SentenceEncoder(directory).encode,
        on_answer=lambda exchange: called.append(exchange.tool),
    )
    return IntentRouter(registry, lambda exchange: called.append(exchange.tool)), light, called


def route(tiers: tuple[IntentRouter, LightRouter, list[str]], text: str) -> str | None:
    """The tool that answers the request, or None when it goes on to the LLM."""
    patterns, light, called = tiers
    called.clear()
    if patterns.respond(text) is None:
        light.respond(text)
    return called[0] if called else None


@pytest.mark.parametrize("text", FOR_THE_LLM)
def test_never_answers_what_belongs_to_the_llm(
    tiers: tuple[IntentRouter, LightRouter, list[str]], text: str
) -> None:
    assert route(tiers, text) is None


def test_recognizes_most_simple_requests(
    tiers: tuple[IntentRouter, LightRouter, list[str]],
) -> None:
    results = [(tool, route(tiers, text), text) for tool, texts in SIMPLE.items() for text in texts]
    wrong = [result for result in results if result[1] not in (result[0], None)]
    missed = [text for _, called, text in results if called is None]
    assert wrong == []
    assert len(missed) <= 0.2 * len(results), missed
