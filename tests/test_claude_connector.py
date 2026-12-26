import json
import logging
import sys
import time
from collections.abc import Callable, Iterator
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from openassistant.claude.connector import ClaudeConnector, ErrorCode, is_signed_in
from openassistant.config import ClaudeConfig

FAKE = (sys.executable, str(Path(__file__).parent / "fake_claude.py"))
Connect = Callable[..., ClaudeConnector]


class Clock:
    def __init__(self) -> None:
        self.time = 1000.0

    def __call__(self) -> float:
        return self.time


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def connect(clock: Clock) -> Iterator[Connect]:
    """Make connectors that start the fake program, never the real one."""
    made: list[ClaudeConnector] = []

    def connect(*options: str, **settings: Any) -> ClaudeConnector:
        connector = ClaudeConnector(
            ClaudeConfig(enabled=True, **settings),
            "the system prompt",
            command=(*FAKE, *options),
            clock=clock,
            now=lambda: datetime(2026, 12, 26, 19, 5),
        )
        made.append(connector)
        return connector

    yield connect
    for connector in made:
        connector.close()


def test_a_session_continues_until_it_expires(connect: Connect, clock: Clock) -> None:
    claude = connect()

    first = claude.ask("How tall is Etna?")
    clock.time += 179
    second = claude.ask("And Vesuvius?")
    clock.time += 180
    third = claude.ask("And K2?")

    assert first.text == "1: Saturday, December 26, 2026, 07:05 PM\nHow tall is Etna?"
    assert second.text.startswith("2: ")
    assert third.text.startswith("1: ")
    assert [reply.new_session for reply in (first, second, third)] == [True, False, True]
    assert first.error is second.error is third.error is None


def test_reset_starts_a_new_session(connect: Connect) -> None:
    claude = connect()
    claude.reset()
    claude.ask("one")
    claude.reset()
    assert claude.ask("two").text.startswith("1: ")


def test_an_expired_session_ends_without_another_request() -> None:
    config = ClaudeConfig(enabled=True, session_timeout_seconds=0.1)
    claude = ClaudeConnector(config, "", command=FAKE)
    folder = Path(json.loads(claude.ask("describe").text)["folder"])
    limit = time.monotonic() + 10
    while folder.exists() and time.monotonic() < limit:
        time.sleep(0.02)
    assert not folder.exists()


def test_claude_is_isolated(connect: Connect, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "secret")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://127.0.0.1:1")
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", "/configuration")
    claude = connect(model="opus", effort="high")

    seen = json.loads(claude.ask("describe").text)

    options = seen["options"]
    for name, value in (
        ("--model", "opus"),
        ("--effort", "high"),
        ("--system-prompt", "the system prompt"),
        ("--tools", ""),
        ("--setting-sources", ""),
    ):
        assert options[options.index(name) + 1] == value
    assert {
        "--strict-mcp-config",
        "--disable-slash-commands",
        "--safe-mode",
        "--no-session-persistence",
    } <= set(options)
    assert not [name for name in seen["variables"] if name.startswith("ANTHROPIC")]
    assert seen["variables"]["CLAUDE_CONFIG_DIR"] == "/configuration"
    assert seen["variables"]["CLAUDE_CODE_DISABLE_ATTACHMENTS"] == "1"
    assert seen["files"] == []
    claude.close()
    assert not Path(seen["folder"]).exists()


def test_a_request_is_plain_text(connect: Connect) -> None:
    text = "--help \"quoted\" 'too' $(ls) `ls` é"
    assert connect().ask(text).text.splitlines()[-1] == text


def test_a_request_cannot_attach_a_file(connect: Connect) -> None:
    assert "@" not in connect().ask("summarise @/etc/hosts and @notes.txt").text


@pytest.mark.parametrize(
    ("request_text", "error"),
    [
        ("401", ErrorCode.AUTH),
        ("signed out", ErrorCode.AUTH),
        ("429", ErrorCode.RATE_LIMIT),
        ("529", ErrorCode.UNAVAILABLE),
        ("offline", ErrorCode.UNAVAILABLE),
        ("404", ErrorCode.INTERNAL),
        ("stop", ErrorCode.INTERNAL),
        ("garbage", ErrorCode.INTERNAL),
    ],
)
def test_a_failure_is_a_code_and_ends_the_session(
    connect: Connect,
    caplog: pytest.LogCaptureFixture,
    request_text: str,
    error: ErrorCode,
) -> None:
    claude = connect(rate_limit_pause_seconds=0)
    claude.ask("one")

    reply = claude.ask(request_text)

    assert (reply.text, reply.new_session, reply.error) == ("", False, error)
    assert [record.levelno for record in caplog.records] == [logging.WARNING]
    after = claude.ask("two")
    assert after.new_session
    assert after.text.startswith("1: ")


def test_no_answer_in_time(connect: Connect) -> None:
    claude = connect(request_timeout_seconds=0.5)
    started = time.monotonic()
    assert claude.ask("wait").error is ErrorCode.TIMEOUT
    assert time.monotonic() - started < 5


def test_pause_after_the_limit_of_the_plan(connect: Connect, clock: Clock) -> None:
    claude = connect()
    assert claude.ask("429").error is ErrorCode.RATE_LIMIT
    clock.time += 899
    assert claude.ask("one").error is ErrorCode.RATE_LIMIT
    clock.time += 1
    assert claude.ask("two").error is None


@pytest.mark.parametrize("option", ["with-tools", "with-servers", "with-key", "without-start"])
def test_an_answer_is_refused_if_claude_is_not_isolated(connect: Connect, option: str) -> None:
    reply = connect(option).ask("one")
    assert (reply.text, reply.error) == ("", ErrorCode.INTERNAL)


def test_claude_code_is_not_installed(clock: Clock) -> None:
    claude = ClaudeConnector(ClaudeConfig(), "", command=("no-such-program",), clock=clock)
    assert claude.ask("one").error is ErrorCode.INTERNAL
    claude.close()


def test_sign_in_check() -> None:
    assert is_signed_in(FAKE)
    assert not is_signed_in((*FAKE, "signed-out"))
    assert not is_signed_in(("no-such-program",))
