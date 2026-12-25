import logging
import re
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from openassist import app as app_module
from openassist.app import build_app
from openassist.assistant import LLM_UNAVAILABLE, Assistant
from openassist.config import Config, LightConfig, LLMConfig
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


def test_built_app_without_a_language_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    closed: list[ChatClient] = []
    close = ChatClient.close

    def record_close(client: ChatClient) -> None:
        closed.append(client)
        close(client)

    monkeypatch.setattr(ChatClient, "close", record_close)
    config = Config(
        data_dir=tmp_path,
        light=LightConfig(enabled=False),
        llm=LLMConfig(base_url="http://127.0.0.1:1/v1"),
    )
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


def no_op(*args: object) -> None:
    return None


def test_built_app_without_the_light_model(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    config = Config(data_dir=tmp_path, llm=LLMConfig(base_url="http://127.0.0.1:1/v1"))
    with build_app(config, announce=no_op, on_slow_tool=no_op) as app:
        assert app.assistant.handle("what time is it").startswith("It's ")
        assert app.assistant.handle("got the time") == LLM_UNAVAILABLE
    assert "The light model is missing or damaged. Run: openassist setup" in caplog.messages


def test_built_app_with_the_light_model(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    class Encoder:
        def __init__(self, directory: Path) -> None:
            assert directory == tmp_path / "light"

        def encode(self, sentence: str) -> NDArray[np.float32]:
            is_time = sentence in ("got the time", "tell me the time", "what time is it")
            return np.array([is_time, not is_time], dtype=np.float32)

    monkeypatch.setattr(app_module, "light_model_is_ready", lambda directory: True)
    monkeypatch.setattr(app_module, "SentenceEncoder", Encoder)
    config = Config(
        data_dir=tmp_path,
        light=LightConfig(threshold=0.01),
        llm=LLMConfig(base_url="http://127.0.0.1:1/v1"),
    )
    with build_app(config, announce=no_op, on_slow_tool=no_op) as app:
        assert app.assistant.handle("got the time").startswith("It's ")
        assert app.assistant.handle("who won the match") == LLM_UNAVAILABLE
