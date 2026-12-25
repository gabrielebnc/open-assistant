"""Countdown timers, kept in memory."""

import itertools
import math
import re
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import partial
from typing import Any, Protocol

from pydantic import BaseModel, Field

from openassist.contracts import Intent, Plugin, PluginContext, Tool, ToolError
from openassist.plugins.durations import format_duration, parse_duration

_MAX_SECONDS = 24 * 3600


class TimerHandle(Protocol):
    """The part of threading.Timer that the service uses."""

    daemon: bool

    def start(self) -> None: ...

    def cancel(self) -> None: ...


@dataclass(frozen=True, slots=True)
class _Running:
    label: str
    seconds: int
    deadline: float
    handle: TimerHandle


class SetTimerArgs(BaseModel):
    hours: int = Field(ge=0, description="Whole hours, 0 if none")
    minutes: int = Field(ge=0, description="Whole minutes, 0 if none")
    seconds: int = Field(ge=0, description="Whole seconds, 0 if none")
    label: str = Field(default="", description="Short name, for example pasta")


class ListTimersArgs(BaseModel):
    pass


class CancelTimerArgs(BaseModel):
    label: str = ""
    all_timers: bool = False


def _label_key(label: str) -> str:
    """Reduce a label to the form in which two labels are compared."""
    words = " ".join(re.split(r"[\s_-]+", label.casefold())).strip()
    return re.sub(r"^(?:the|my|an?) |(?<!\S)timer$", "", words).strip()


def _capitalize(text: str) -> str:
    return text[:1].upper() + text[1:]


class TimerService:
    """The running timers. Safe to use from any thread."""

    def __init__(
        self,
        announce: Callable[[str], None],
        clock: Callable[[], float] = time.monotonic,
        timer_factory: Callable[[float, Callable[[], None]], TimerHandle] = threading.Timer,
    ) -> None:
        self._announce = announce
        self._clock = clock
        self._timer_factory = timer_factory
        self._lock = threading.Lock()
        self._running: dict[int, _Running] = {}
        self._ids = itertools.count()

    def set_timer(self, args: SetTimerArgs) -> str:
        seconds = args.hours * 3600 + args.minutes * 60 + args.seconds
        if seconds == 0:
            raise ToolError("A timer needs a duration.")
        if seconds > _MAX_SECONDS:
            raise ToolError("Timers can be at most 24 hours long.")
        label = args.label.strip()
        with self._lock:
            key = next(self._ids)
            handle = self._timer_factory(seconds, partial(self._fire, key))
            handle.daemon = True
            handle.start()
            self._running[key] = _Running(label, seconds, self._clock() + seconds, handle)
        name = f"{_capitalize(label)} timer" if label else "Timer"
        return f"{name} set for {format_duration(seconds)}."

    def list_timers(self, args: ListTimersArgs) -> str:
        with self._lock:
            running = sorted(self._running.values(), key=lambda timer: timer.deadline)
            now = self._clock()
        if not running:
            return "You have no timers running."
        sentences = []
        for timer in running:
            name = f"{timer.label} timer" if timer.label else "timer"
            # Rounding first keeps float error from adding a whole second.
            left = max(0, math.ceil(round(timer.deadline - now, 3)))
            sentences.append(f"Your {name} has {format_duration(left)} left.")
        return " ".join(sentences)

    def cancel_timer(self, args: CancelTimerArgs) -> str:
        label = _label_key(args.label)
        with self._lock:
            if not self._running:
                return "You have no timers running."
            if args.all_timers:
                self._cancel_all()
                return "All timers cancelled."
            matches = self._find(label)
            if not matches:
                return f"I can't find the {label} timer."
            if not label and len(matches) > 1:
                return (
                    f"You have {len(matches)} timers running. "
                    "Tell me which one to cancel, or say cancel all timers."
                )
            key, timer = min(matches, key=lambda match: match[1].deadline)
            timer.handle.cancel()
            del self._running[key]
        return f"{_capitalize(timer.label)} timer cancelled." if timer.label else "Timer cancelled."

    def _find(self, label: str) -> list[tuple[int, _Running]]:
        """The timers meant by a label key: by name, else by duration, else by part of the name.

        An empty label means every timer. The caller holds the lock.
        """
        running = list(self._running.items())
        if not label:
            return running
        seconds = parse_duration(label)
        words = set(label.split())
        tests: tuple[Callable[[_Running], bool], ...] = (
            lambda timer: _label_key(timer.label) == label,
            lambda timer: timer.seconds == seconds,
            lambda timer: words <= set(_label_key(timer.label).split()),
        )
        for test in tests:
            matches = [(key, timer) for key, timer in running if test(timer)]
            if matches:
                return matches
        return []

    def close(self) -> None:
        with self._lock:
            self._cancel_all()

    def _cancel_all(self) -> None:
        """Cancel every timer. The caller holds the lock."""
        for timer in self._running.values():
            timer.handle.cancel()
        self._running.clear()

    def _fire(self, key: int) -> None:
        with self._lock:
            timer = self._running.pop(key, None)
        if timer is None:
            return
        if timer.label:
            self._announce(f"Timer done: {timer.label}.")
        else:
            self._announce(f"Your timer for {format_duration(timer.seconds)} is done.")


def _is_name(label: str) -> bool:
    """Whether a label names one timer, rather than holding a second request or a position."""
    return _NOT_IN_A_NAME.isdisjoint(label.split())


def _set_args(match: re.Match[str]) -> Mapping[str, Any] | None:
    total = parse_duration(match["duration"])
    label = match.groupdict().get("label") or ""
    if total is None or not _is_name(label):
        return None
    hours, rest = divmod(total, 3600)
    minutes, seconds = divmod(rest, 60)
    return {"hours": hours, "minutes": minutes, "seconds": seconds, "label": label}


def _cancel_args(match: re.Match[str]) -> Mapping[str, Any] | None:
    label = match["label"]
    # A duration may hold "second" or "and", as in "the 30 second timer".
    return {"label": label} if parse_duration(label) or _is_name(label) else None


_NOT_IN_A_NAME = frozenset(
    {"all", "and", "both", "every", "first", "last", "next", "or", "other", "second"}
)
_DURATION = r"(?P<duration>.+?)"
_LABEL = r"(?P<label>[a-z][a-z ]*?)"
_SET = r"(?:set|start|create)(?: me)?(?: a new| another| an?| the| my)?"
_CANCEL = r"(?:cancel|stop|clear|delete)"
_WHICH = r"(?: an?| the| my| this| that)?"

_SET_PHRASES = (
    rf"{_SET} timer (?:for|of) {_DURATION}(?: for (?:the |my )?{_LABEL})?",
    rf"{_SET} {_LABEL} timer (?:for|of) {_DURATION}",
    rf"{_SET} {_DURATION} timer(?: for (?:the |my )?{_LABEL})?",
    rf"timer (?:for )?{_DURATION}",
)
_LIST_PHRASES = (
    r"how (?:long|much time)(?: is| do i have)? (?:left|remaining)(?: on (?:my|the) timers?)?",
    r"(?:what|which) timers (?:do i have|are running)",
    r"list (?:my |the )?timers",
)


def _intents() -> tuple[Intent, ...]:
    return (
        *(Intent("set_timer", re.compile(phrase), _set_args) for phrase in _SET_PHRASES),
        *(Intent("list_timers", re.compile(phrase), lambda match: {}) for phrase in _LIST_PHRASES),
        Intent(
            "cancel_timer",
            re.compile(rf"{_CANCEL}(?: all(?: of)?)?(?: my| the)? timers"),
            lambda match: {"all_timers": True},
        ),
        Intent("cancel_timer", re.compile(rf"{_CANCEL}{_WHICH} timer"), lambda match: {}),
        Intent(
            "cancel_timer",
            re.compile(rf"{_CANCEL}{_WHICH} (?P<label>[a-z0-9][a-z0-9 .]*?) timer"),
            _cancel_args,
        ),
    )


def build_plugin(service: TimerService) -> Plugin:
    return Plugin(
        name="timers",
        tools=(
            Tool(
                "set_timer",
                "Start a countdown timer or a reminder that goes off after an amount of time.",
                SetTimerArgs,
                service.set_timer,
            ),
            Tool(
                "list_timers",
                "List running timers and the time left on them.",
                ListTimersArgs,
                service.list_timers,
            ),
            Tool("cancel_timer", "Cancel a running timer.", CancelTimerArgs, service.cancel_timer),
        ),
        intents=_intents(),
        close=service.close,
    )


def create_plugin(context: PluginContext) -> Plugin:
    return build_plugin(TimerService(context.announce))
