"""Asks Claude through the Claude Code command line, with a Claude subscription.

Claude gets no tools, no files and none of the user's own Claude Code setup. One `claude` process
answers the requests of one session. It is told to save nothing, so ending it forgets the session.
"""

import json
import logging
import os
import queue
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable, Sequence
from contextlib import suppress
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Any

from openassistant.config import ClaudeConfig

logger = logging.getLogger(__name__)

# Only these variables reach Claude Code. An API key, which is billed per request, never does.
_KEPT_VARIABLES = (
    "HOME",
    "PATH",
    "USER",
    "LOGNAME",
    "TMPDIR",
    "LANG",
    "CLAUDE_CONFIG_DIR",
    "CLAUDE_CODE_OAUTH_TOKEN",
)
_VARIABLES = {
    "CLAUDE_CODE_DISABLE_ATTACHMENTS": "1",  # or "@name" in a request sends that file
    "CLAUDE_CODE_MAX_RETRIES": "1",
    "DISABLE_AUTOUPDATER": "1",
}
# Constants, not settings: tools are only added with a change of the code, here and in `_check`.
_ISOLATION = (
    "--tools",
    "",
    "--strict-mcp-config",
    "--disable-slash-commands",
    "--setting-sources",
    "",
    "--safe-mode",
    "--permission-mode",
    "dontAsk",
    "--no-session-persistence",
)
_STREAMS = ("--input-format", "stream-json", "--output-format", "stream-json", "--verbose")
_STOP_SECONDS = 2.0
_SIGN_IN_CHECK_SECONDS = 10.0


class ErrorCode(Enum):
    TIMEOUT = "timeout"
    UNAVAILABLE = "unavailable"  # no network, or the service is overloaded
    RATE_LIMIT = "rate_limit"  # the limit of the plan is reached
    AUTH = "auth"  # the sign-in is missing or expired
    INTERNAL = "internal"  # anything else


@dataclass(frozen=True, slots=True)
class Reply:
    """`text` is empty after an error. `new_session` means that no earlier request was known."""

    text: str
    new_session: bool
    duration_ms: int
    error: ErrorCode | None = None


class _Failure(Exception):
    def __init__(self, code: ErrorCode, reason: str) -> None:
        super().__init__(reason)
        self.code = code


def _environment() -> dict[str, str]:
    kept = {name: os.environ[name] for name in _KEPT_VARIABLES if name in os.environ}
    return kept | _VARIABLES


def is_signed_in(command: Sequence[str] = ("claude",)) -> bool:
    """Whether Claude Code is installed and signed in. This does not use the plan."""
    try:
        status = subprocess.run(
            [*command, "auth", "status"],
            env=_environment(),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=_SIGN_IN_CHECK_SECONDS,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return status.returncode == 0


def _read_failure(result: dict[str, Any]) -> _Failure:
    status = result.get("api_error_status")
    kind = result.get("api_error")
    if status in (401, 403) or kind == "no_credential":
        code = ErrorCode.AUTH
    elif status == 429:
        code = ErrorCode.RATE_LIMIT
    elif kind == "connection_failed" or (isinstance(status, int) and status >= 500):
        code = ErrorCode.UNAVAILABLE
    else:
        code = ErrorCode.INTERNAL
    return _Failure(code, str(result.get("result")))


class _Session:
    """One running `claude` process in an empty folder of its own."""

    def __init__(self, command: Sequence[str]) -> None:
        self._folder = tempfile.TemporaryDirectory(prefix="openassistant-claude-")
        self._lines: queue.Queue[str] = queue.Queue()
        self._is_checked = False
        try:
            self._process = subprocess.Popen(
                command,
                cwd=self._folder.name,
                env=_environment(),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                encoding="utf-8",
            )
        except OSError as error:
            self._folder.cleanup()
            raise _Failure(ErrorCode.INTERNAL, f"Claude Code did not start: {error}") from error
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        assert self._process.stdout
        with self._process.stdout as lines:
            for line in lines:
                self._lines.put(line)
        self._lines.put("")

    def ask(self, text: str, timeout: float) -> str:
        assert self._process.stdin
        deadline = time.monotonic() + timeout
        message = {"type": "user", "message": {"role": "user", "content": text}}
        with suppress(OSError):  # it has stopped, which the empty line tells below
            self._process.stdin.write(json.dumps(message) + "\n")
            self._process.stdin.flush()
        while True:
            try:
                line = self._lines.get(timeout=max(0.0, deadline - time.monotonic()))
            except queue.Empty:
                raise _Failure(ErrorCode.TIMEOUT, f"no answer in {timeout:g} seconds") from None
            if not line:
                raise _Failure(ErrorCode.INTERNAL, "Claude Code stopped")
            event = self._parse(line)
            if event.get("type") == "system" and event.get("subtype") == "init":
                self._check(event)
            elif event.get("type") == "result":
                if event.get("is_error") is not False:
                    raise _read_failure(event)
                if not self._is_checked:
                    raise _Failure(ErrorCode.INTERNAL, "Claude Code did not list its tools")
                return str(event.get("result", ""))

    def _parse(self, line: str) -> dict[str, Any]:
        try:
            event = json.loads(line)
        except ValueError:
            event = None
        if not isinstance(event, dict):
            raise _Failure(ErrorCode.INTERNAL, "Claude Code wrote something that is not JSON")
        return event

    def _check(self, start: dict[str, Any]) -> None:
        """Refuse to go on if a version of Claude Code ignores what it was told."""
        if start.get("tools") != [] or start.get("mcp_servers") != []:
            raise _Failure(ErrorCode.INTERNAL, "Claude Code has tools, although none are allowed")
        if start.get("apiKeySource") != "none":
            raise _Failure(ErrorCode.INTERNAL, "Claude Code uses an API key, not the subscription")
        self._is_checked = True

    def close(self) -> None:
        self._process.terminate()
        try:
            self._process.wait(_STOP_SECONDS)
        except subprocess.TimeoutExpired:
            self._process.kill()
            self._process.wait()
        assert self._process.stdin
        with suppress(OSError):
            self._process.stdin.close()
        self._folder.cleanup()


class ClaudeConnector:
    """Answers one request at a time. A failure is an error code in the reply, not an exception."""

    def __init__(
        self,
        config: ClaudeConfig,
        system_prompt: str,
        *,
        command: Sequence[str] = ("claude",),
        clock: Callable[[], float] = time.monotonic,
        now: Callable[[], datetime] = datetime.now,
    ) -> None:
        self._config = config
        self._command = (
            *command,
            "-p",
            *("--model", config.model),
            *("--effort", config.effort),
            *("--system-prompt", system_prompt),
            *_ISOLATION,
            *_STREAMS,
        )
        self._clock = clock
        self._now = now
        self._lock = threading.Lock()
        self._session: _Session | None = None
        self._last_answer = 0.0
        self._expiry: threading.Timer | None = None
        self._paused_until = 0.0  # after the limit of the plan was reached

    def ask(self, text: str) -> Reply:
        """Return the answer. A request soon after the last answer continues its session."""
        with self._lock:
            started = self._clock()
            if started < self._paused_until:
                return Reply("", True, 0, ErrorCode.RATE_LIMIT)
            self._end_expired_session()
            is_new = self._session is None
            answer, error = "", None
            try:
                if self._session is None:
                    self._session = _Session(self._command)
                answer = self._session.ask(
                    self._request(text), self._config.request_timeout_seconds
                )
            except _Failure as failure:
                error = failure.code
                logger.warning("Claude did not answer (%s): %s", error.value, failure)
                self._end_session()
                if error is ErrorCode.RATE_LIMIT:
                    self._paused_until = self._clock() + self._config.rate_limit_pause_seconds
            else:
                self._last_answer = self._clock()
                self._start_expiry()
            duration = round((self._clock() - started) * 1000)
            logger.debug("Claude: %d ms, new session: %s", duration, is_new)
            return Reply(answer, is_new, duration, error)

    def reset(self) -> None:
        """Forget everything that was said."""
        with self._lock:
            self._end_session()

    def close(self) -> None:
        self.reset()

    def _request(self, text: str) -> str:
        now = self._now()
        # Claude Code sends the file whose name follows an "@".
        text = text.replace("@", " at ")
        return f"{now:%A}, {now:%B} {now.day}, {now.year}, {now:%I:%M %p}\n{text}"

    def _start_expiry(self) -> None:
        """End the session in time even without another request, to stop its process."""
        if self._expiry:
            self._expiry.cancel()
        self._expiry = threading.Timer(self._config.session_timeout_seconds, self._expire)
        self._expiry.daemon = True
        self._expiry.start()

    def _expire(self) -> None:
        with self._lock:
            self._end_expired_session()

    def _end_expired_session(self) -> None:
        if self._clock() - self._last_answer >= self._config.session_timeout_seconds:
            self._end_session()

    def _end_session(self) -> None:
        if self._expiry:
            self._expiry.cancel()
            self._expiry = None
        if self._session:
            self._session.close()
            self._session = None
