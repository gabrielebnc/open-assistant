import logging
import re

import pytest

from openassist.app import build_app
from openassist.assistant import Assistant
from openassist.config import Config, LLMConfig
from openassist.contracts import LLMUnavailableError
from openassist.llm.client import ChatClient


class FakeResponder:
    def __init__(self, reply: str | None = None, error: Exception | None = None) -> None:
        self.reply = reply
        self.error = error
        self.heard: list[str] = []

    def respond(self, text: str) -> str | None:
        self.heard.append(text)
        if self.error is not None:
            raise self.error
        return self.reply


@pytest.mark.parametrize(
    "text",
    ["", "  ", "Hey Jarvis.", "Stop.", "cancel", "Never mind", "Nevermind!", "Be quiet, please"],
)
def test_says_nothing_without_asking_a_responder(text: str) -> None:
    responder = FakeResponder("reply")

    assert Assistant([responder]).handle(text) == ""
    assert responder.heard == []


def test_first_reply_wins_and_later_tiers_are_not_asked() -> None:
    first, second, third = FakeResponder(), FakeResponder("second"), FakeResponder("third")

    assert Assistant([first, second, third]).handle("Stop the music.") == "second"
    assert first.heard == second.heard == ["Stop the music."]
    assert third.heard == []


def test_empty_reply_is_a_reply() -> None:
    second = FakeResponder("second")

    assert Assistant([FakeResponder(""), second]).handle("hello") == ""
    assert second.heard == []


@pytest.mark.parametrize("responders", [[], [FakeResponder()]])
def test_nobody_answers(responders: list[FakeResponder]) -> None:
    assert Assistant(responders).handle("hello") == "Sorry, I can't help with that."


def test_unreachable_language_model(caplog: pytest.LogCaptureFixture) -> None:
    responder = FakeResponder(error=LLMUnavailableError("connection refused"))

    reply = Assistant([responder]).handle("hello")

    assert reply == "I can't reach my language model right now."
    assert [(r.levelno, r.getMessage()) for r in caplog.records] == [
        (logging.WARNING, "connection refused")
    ]


def test_unexpected_error(caplog: pytest.LogCaptureFixture) -> None:
    responder = FakeResponder(error=RuntimeError("boom"))

    reply = Assistant([responder]).handle("hello")

    assert reply == "Sorry, something went wrong."
    (record,) = caplog.records
    assert record.levelno == logging.ERROR
    assert record.exc_info
    assert record.exc_info[1] is responder.error


def test_built_app_without_a_language_model(monkeypatch: pytest.MonkeyPatch) -> None:
    closed: list[ChatClient] = []
    close = ChatClient.close

    def record_close(client: ChatClient) -> None:
        closed.append(client)
        close(client)

    monkeypatch.setattr(ChatClient, "close", record_close)
    config = Config(llm=LLMConfig(base_url="http://127.0.0.1:1/v1"))
    announced: list[str] = []
    slow: list[bool] = []

    def on_slow_tool() -> None:
        slow.append(True)

    with build_app(config, announce=announced.append, on_slow_tool=on_slow_tool) as app:
        time_reply = app.assistant.handle("what time is it")
        assert re.fullmatch(r"It's \d{1,2}:\d{2} [AP]M\.", time_reply)
        assert (
            app.assistant.handle("tell me a joke") == "I can't reach my language model right now."
        )
        assert app.assistant.handle("set a timer for 10 minutes") == "Timer set for 10 minutes."
        assert app.registry.call("list_timers", {}).startswith("Your timer has ")
        assert closed == []

    assert app.registry.call("list_timers", {}) == "You have no timers running."
    assert len(closed) == 1
    assert announced == []
    assert slow == []
