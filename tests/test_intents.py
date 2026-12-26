import re
from collections.abc import Callable, Mapping
from typing import Any

import pytest
from pydantic import BaseModel

from openassistant.contracts import Exchange, Intent, Plugin, Responder, Tool, ToolError
from openassistant.intents import IntentRouter, normalize, tidy
from openassistant.registry import ToolRegistry


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Hey Jarvis, what time is it, please?", "what time is it"),
        ("Set a 1.5-hour timer.", "set a 1.5 hour timer"),
        ("Jarvis", ""),
        ("tell me about nowhere", "tell me about nowhere"),
        ("What\u2019s  the   date?!", "what's the date"),
        ('say "hi"; then: go.', "say hi then go"),
        ("version 2. then .5", "version 2 then 5"),
        ("OK Mycroft stop", "stop"),
        ("okay nabu stop", "stop"),
        ("Alexa, stop", "stop"),
        ("jarvis jarvis", "jarvis"),
        ("ask jarvis", "ask jarvis"),
        ("jarvisson", "jarvisson"),
        ("please can you could you would you will you stop", "stop"),
        ("stop now please thanks thank you right now", "stop"),
        ("pleased to meet you", "pleased to meet you"),
        ("can yours", "can yours"),
        ("do you know", "do you know"),
        ("please", ""),
        ("thank you", ""),
        ("", ""),
    ],
)
def test_normalize(text: str, expected: str) -> None:
    assert normalize(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Hey Jarvis, could you add Milk, please?", "add Milk"),
        ("okay", "okay"),
        ("canyon", "canyon"),
    ],
)
def test_tidy(text: str, expected: str) -> None:
    assert tidy(text) == expected


class Args(BaseModel):
    word: str


def make_router(
    *intents: Intent, handler: Callable[[Args], str] = lambda args: args.word
) -> IntentRouter:
    registry = ToolRegistry()
    registry.add_plugin(Plugin("p", (Tool("say", "Says a word", Args, handler),), intents))
    return IntentRouter(registry)


def make_intent(pattern: str, arguments: Mapping[str, Any] | None) -> Intent:
    return Intent("say", re.compile(pattern), lambda match: arguments)


def test_router_is_a_responder_and_uses_the_match() -> None:
    intent = Intent("say", re.compile(r"say (?P<word>\w+)"), lambda match: match.groupdict())
    router: Responder = make_router(intent)
    assert router.respond("Jarvis, say hello, please.") == "hello"


def test_empty_utterance_is_passed_on() -> None:
    assert make_router(make_intent(".*", {"word": "x"})).respond("Jarvis") is None


def test_pattern_must_match_the_whole_utterance() -> None:
    assert make_router(make_intent("say", {"word": "x"})).respond("say more") is None


def test_first_matching_intent_wins() -> None:
    router = make_router(
        make_intent("go", {"word": "first"}), make_intent("go", {"word": "second"})
    )
    assert router.respond("go") == "first"


def test_none_arguments_try_the_next_intent() -> None:
    router = make_router(make_intent("go", None), make_intent("go", {"word": "second"}))
    assert router.respond("go") == "second"
    assert make_router(make_intent("go", None)).respond("go") is None


def test_reports_an_answer_with_its_tool_call() -> None:
    answers: list[Exchange] = []
    registry = ToolRegistry()
    tool = Tool("say", "Says a word", Args, lambda args: args.word)
    registry.add_plugin(Plugin("p", (tool,), (make_intent("go", {"word": "x"}),)))
    router = IntentRouter(registry, answers.append)

    router.respond("Go!")
    router.respond("something else")

    assert answers == [Exchange("Go!", "say", {"word": "x"}, "x")]


def test_tool_error_message_is_the_reply() -> None:
    def fail(args: Args) -> str:
        raise ToolError("No network.")

    router = make_router(make_intent("go", {"word": "x"}), handler=fail)
    assert router.respond("go") == "No network."


@pytest.mark.parametrize(("keep_text", "expected"), [(True, "Milk, Eggs"), (False, "milk eggs")])
def test_only_an_intent_with_keep_text_gets_capitals_and_commas(
    keep_text: bool, expected: str
) -> None:
    intent = Intent(
        "say",
        re.compile(r"say (?P<word>.+)", re.IGNORECASE),
        lambda match: {"word": match["word"]},
        keep_text=keep_text,
    )
    assert make_router(intent).respond("Hey Jarvis, say Milk, Eggs, please.") == expected
