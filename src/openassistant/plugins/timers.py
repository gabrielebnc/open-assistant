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

from openassistant.contracts import Examples, Intent, Panel, Plugin, PluginContext, Tool, ToolError
from openassistant.plugins.durations import format_duration, parse_duration, split_duration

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

    def is_running(self) -> bool:
        """Whether any timer is running."""
        with self._lock:
            return bool(self._running)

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

    def panel(self) -> Mapping[str, Any]:
        """The running timers for a display, the next one to finish first."""
        with self._lock:
            running = sorted(self._running.values(), key=lambda timer: timer.deadline)
            now = self._clock()
        return {
            "timers": [
                {
                    "label": timer.label,
                    "seconds": timer.seconds,
                    "seconds_left": max(0, math.ceil(round(timer.deadline - now, 3))),
                }
                for timer in running
            ]
        }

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
    r"how (?:long|much time)(?: is| do i have)? (?:left|remaining)"
    r"(?: on (?:(?:my|the) timers?|it))?",
    r"(?:what|which) timers (?:do i have|are running)",
    r"list (?:my |the )?timers",
)


_SET_EXAMPLES = (
    "set a timer for 10 minutes",
    "start a 5 minute timer",
    "timer for 30 seconds",
    "set a pasta timer for 12 minutes",
    "give me a one hour timer",
    "tell me when 10 minutes have passed",
    "let me know in 15 minutes",
    "count down 20 minutes",
    "wake me in half an hour",
    "alert me in 5 minutes",
    "i need a timer for 2 hours",
    "can you time 3 minutes",
    "start counting 45 seconds",
    "put 8 minutes on the clock",
    "make a timer of 25 minutes",
    "start a one hour timer",
    "new timer for 10 minutes",
    "time 6 minutes for me",
    "ping me in 20 minutes",
    "call me in an hour",
    "set a rice timer for 18 minutes",
    "can you start a 40 second timer",
    "run a 3 minute timer",
    "nudge me after 15 minutes",
)
_LIST_EXAMPLES = (
    "how long is left",
    "how much time is left on the timer",
    "how long is left on my timer",
    "what timers do i have",
    "list my timers",
    "are any timers running",
    "how long until my timer is done",
    "when is the timer going to finish",
    "how many minutes are left on it",
    "check the timer",
    "is the pasta timer still running",
    "how long does the timer have left",
    "what's the status of my timer",
    "how much longer for the oven timer",
    "show timers",
    "how much longer",
    "time left",
    "how long is there left",
    "how far along is my timer",
    "is there still time on the timer",
    "how is the timer doing",
)
_CANCEL_EXAMPLES = (
    "cancel the timer",
    "stop the timer",
    "cancel all timers",
    "delete my timer",
    "turn the timer off",
    "cancel the pasta timer",
    "clear all my timers",
    "i don't need that timer any more",
    "remove the timer",
    "end the timer now",
    "forget about the timer",
    "get rid of the timer",
    "stop my oven timer",
    "kill the timer",
    "dismiss the timer",
    "never mind that timer",
    "shut the timer off",
    "switch off the rice timer",
    "i changed my mind about the timer",
    "abort the timer",
)
# "I don't need the timer" and "never mind the timer" do ask to cancel it.
_NEGATED = re.compile(
    r"\b(?:don't|do not|never)\b(?! mind\b| (?:need|want) (?:the|my|that|this|a|any)\b)"
)
# Questions about a timer, and remarks. They must not start or cancel one.
_NOT_A_COMMAND = re.compile(
    r"^(?:am|are|can i|did|do|does|has|have|how|is|should|was|were|what|when|who|why)\b"
    r"|^i (?:already|have|had|just|set)\b|^see you\b"
)
# What follows is a task or a second request, which only the LLM can put into words.
_MORE_THAN_A_TIMER = re.compile(r"\b(?:and|then|to|at|every|about|more|extra|longer|shorter)\b|\d")
# After "5 minute" these words still ask for a timer. Others do not, as in "a 5 minute recipe".
_AFTER_DURATION = re.compile(
    r"(?:on the clock|for me|from now|(?:have|has) (?:passed|gone by)|(?:are|is) (?:up|over))?"
)
_TOO_VAGUE = frozenset({"add", "give me", "i need", "make it"})
# The only forms that cancel: a known verb, then the timers. A longer request may hold a condition
# or an exception, and another verb may ask for the opposite, as in "leave the timer".
_ASK_TO_CANCEL = (
    r"(?:(?:actually|just|no|oh|ok|okay|well|let's|you can|i want(?: you)? to|i'd like(?: you)? to"
    r"|i need you to) )*"
    r"(?:abort|cancel|clear|delete|dismiss|ditch|drop|end|forget(?: about)?|get rid of|kill"
    r"|never ?mind|remove|scrap|stop|shut down|(?:shut|switch|turn)(?: off|(?=.* off$))"
    r"|i (?:don't|do not|no longer) (?:need|want)(?! (?:all|both|every)\b|.* off$)"
    r"|i changed my mind about)"
)
_CANCEL_ALL = re.compile(
    rf"{_ASK_TO_CANCEL} (?:all|both|every|my|the|these|those)(?: of)?(?: my| the| these| those)?"
    r" timers?(?: off| any ?more)?"
)
_CANCEL_ONE = re.compile(
    rf"{_ASK_TO_CANCEL} (?:the|my|that|this)(?: (?P<name>[a-z]+))? timer"
    r"(?: off| any ?more| for (?:the|my) (?P<purpose>[a-z]+))?"
)
_NOT_A_CANCELLATION = re.compile(
    r"\b(?:and|besides|but|except|from|keep|not|or|other|unless|without"
    r"|change|mute|pause|rename|reset|restart|resume|silence)\b|\d"
)
_NAMED_TIMER = re.compile(
    r"\b(?:the|my|an?) (?P<before>[a-z]+) timer\b|\bfor (?:the|my) (?P<after>[a-z]+)$"
)
_NOT_A_NAME = _NOT_IN_A_NAME | {"new", "timer", "whole", "quick", "short", "long"}


def _named_label(utterance: str) -> str:
    """The name in a phrase such as "the pasta timer", or an empty string."""
    match = _NAMED_TIMER.search(utterance)
    label = (match["before"] or match["after"]) if match else ""
    return "" if label in _NOT_A_NAME else label


def _set_from_words(utterance: str) -> Mapping[str, Any] | None:
    found = split_duration(utterance)
    if found is None or _NEGATED.search(utterance) or _NOT_A_COMMAND.search(utterance):
        return None
    total, before, after = found
    rest = f"{before} {after}".strip()
    if _MORE_THAN_A_TIMER.search(rest):
        return None
    if "timer" not in rest and (
        not _AFTER_DURATION.fullmatch(after) or (not after and before in _TOO_VAGUE)
    ):
        return None
    minutes, seconds = divmod(total, 60)
    return {"hours": 0, "minutes": minutes, "seconds": seconds, "label": _named_label(rest)}


def _cancel_from_words(utterance: str) -> Mapping[str, Any] | None:
    if any(
        pattern.search(utterance) for pattern in (_NEGATED, _NOT_A_COMMAND, _NOT_A_CANCELLATION)
    ):
        return None
    if re.search(r"\btimers\b|\b(?:all|both|every)\b", utterance):
        return {"all_timers": True} if _CANCEL_ALL.fullmatch(utterance) else None
    match = _CANCEL_ONE.fullmatch(utterance)
    if match is None:
        return None
    label = match["name"] or match["purpose"] or ""
    if not _is_name(label):
        return None
    return {"label": "" if label in _NOT_A_NAME else label}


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
    def list_args(utterance: str) -> Mapping[str, Any] | None:
        """Without the word, "how much longer?" is only about a timer when one is running."""
        if re.search(r"\b(?:been|did|was)\b", utterance):  # about the past, which is not kept
            return None
        return {} if "timer" in utterance or service.is_running() else None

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
        examples=(
            Examples("set_timer", _SET_EXAMPLES, _set_from_words),
            Examples("list_timers", _LIST_EXAMPLES, list_args),
            Examples("cancel_timer", _CANCEL_EXAMPLES, _cancel_from_words),
        ),
        close=service.close,
        panels=(Panel("timers", "Timers", "timers", service.panel),),
    )


def create_plugin(context: PluginContext) -> Plugin:
    return build_plugin(TimerService(context.announce))
