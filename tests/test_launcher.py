import logging
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from openassistant.display import launcher

URL = "http://127.0.0.1:1234"


class FakeProcess:
    """Stands in for the window process, and records how it was started and stopped."""

    def __init__(self, stuck: bool = False) -> None:
        self.stuck = stuck
        self.command: list[str] = []
        self.options: dict[str, Any] = {}
        self.calls: list[str] = []

    def terminate(self) -> None:
        self.calls.append("terminate")

    def kill(self) -> None:
        self.calls.append("kill")
        self.stuck = False

    def wait(self, timeout: float | None = None) -> int:
        self.calls.append("wait")
        if self.stuck:
            assert timeout is not None
            raise subprocess.TimeoutExpired(self.command, timeout)
        return 0


def install_fake_process(monkeypatch: pytest.MonkeyPatch, stuck: bool = False) -> FakeProcess:
    process = FakeProcess(stuck)

    def popen(command: list[str], **options: Any) -> FakeProcess:
        process.command = command
        process.options = options
        return process

    monkeypatch.setattr(launcher, "find_spec", lambda name: object())
    monkeypatch.setattr(subprocess, "Popen", popen)
    return process


def test_window_runs_as_its_own_process(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    process = install_fake_process(monkeypatch)
    layout = tmp_path / "window.ini"

    with launcher.window(URL, layout):
        assert process.calls == []

    assert process.command == [sys.executable, "-m", "openassistant.window.main", URL, str(layout)]
    assert process.options["stdin"] == subprocess.DEVNULL
    assert process.calls == ["terminate", "wait"]


def test_window_is_terminated_on_an_exception(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    process = install_fake_process(monkeypatch)

    with pytest.raises(KeyboardInterrupt), launcher.window(URL, tmp_path / "window.ini"):
        raise KeyboardInterrupt

    assert process.calls == ["terminate", "wait"]


def test_window_that_does_not_stop_is_killed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    process = install_fake_process(monkeypatch, stuck=True)

    with launcher.window(URL, tmp_path / "window.ini"):
        pass

    assert process.calls == ["terminate", "wait", "kill", "wait"]


def test_window_without_the_library_only_warns(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    process = install_fake_process(monkeypatch)
    monkeypatch.setattr(launcher, "find_spec", lambda name: None)
    entered = False

    with launcher.window(URL, tmp_path / "window.ini"):
        entered = True

    assert entered
    assert process.command == []
    assert process.calls == []
    (record,) = caplog.records
    assert record.levelno == logging.WARNING
    assert record.getMessage() == launcher.WINDOW_MISSING
