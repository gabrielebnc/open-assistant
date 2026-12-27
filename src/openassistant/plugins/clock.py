"""The current time and date."""

import re
from collections.abc import Callable, Mapping
from datetime import datetime
from functools import cache
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError, available_timezones

from pydantic import BaseModel, Field

from openassistant.contracts import Examples, Intent, Panel, Plugin, PluginContext, Tool, ToolError

_TIME_PHRASES = re.compile(
    r"(?:do you know )?what time (?:is it|it is)"
    r"|what(?:'s| is) the (?:current )?time"
    r"|tell me the time"
    r"|time is it"
)
_DATE_PHRASES = re.compile(
    r"what(?:'s| is) (?:the date|today's date)(?: today)?"
    r"|what day (?:is it|is today)(?: today)?"
)
_PLACE_PHRASES = re.compile(
    r"(?:(?:do you know )?what time (?:is it|it is)|(?:what(?:'s| is) )?the (?:current )?time"
    r"|tell me the time|current time|time) in (?P<city>[a-z ]+)"
)
_TIME_EXAMPLES = (
    "what time is it",
    "tell me the time",
    "what's the current time",
    "do you know the time",
    "can you tell me the time please",
    "have you got the time",
    "what's the time now",
    "what time do you have",
    "give me the time",
    "i need to know the time",
    "how late is it",
    "check the time for me",
    "what is the hour",
    "say the time",
    "what time is it here",
    "time check",
    "is it late",
    "what does my watch say",
    "what time are we at",
    "is it noon yet",
)
_DATE_EXAMPLES = (
    "what's the date",
    "what day is it",
    "what's today's date",
    "tell me today's date",
    "which day is today",
    "what is the date today",
    "what day of the week is it today",
    "what month are we in",
    "what year is this",
    "is today monday",
    "what's the day today",
    "give me the date",
    "do you know what day it is",
    "what's the current date",
    "today is what day",
    "what year is it",
    "which month is it",
    "is it the weekend yet",
    "is today tuesday",
    "what's the date and the day",
)
# Words that ask for something else than the time or date here and now, such as "in Rome".
_NOT_NOW = re.compile(
    r"\b(?:tomorrow|yesterday|next|last|ago|was|will|there|holiday|century)\b"
    r"|\b(?:in|at|for|until|when|after|before) (?!me\b)\w|\b(?:have time|on today)$"
)
_CONTINENTS = frozenset(
    {"Africa", "America", "Asia", "Atlantic", "Australia", "Europe", "Indian", "Pacific"}
)


@cache
def _zones_by_city() -> dict[str, str]:
    """The time zones that are named after a city, such as Asia/Tokyo."""
    parts = {name: name.split("/") for name in available_timezones()}
    return {
        path[1].replace("_", " ").lower(): name
        for name, path in parts.items()
        if len(path) == 2 and path[0] in _CONTINENTS
    }


def _place_args(match: re.Match[str]) -> Mapping[str, Any] | None:
    zone = _zones_by_city().get(match["city"])
    return {"timezone": zone} if zone else None


def _now_args(utterance: str) -> Mapping[str, Any] | None:
    return None if _NOT_NOW.search(utterance) else {}


class TimeArgs(BaseModel):
    pass


class PlaceTimeArgs(BaseModel):
    timezone: str = Field(description="IANA time zone of that place, such as Asia/Tokyo")


class DateArgs(BaseModel):
    pass


def _clock_time(time: datetime) -> str:
    return f"{time.hour % 12 or 12}:{time.minute:02} {time:%p}"


def build_plugin(now: Callable[[ZoneInfo | None], datetime]) -> Plugin:
    """Build the clock plugin around `now`, which returns the time in a zone or locally."""

    def get_time(args: TimeArgs) -> str:
        return f"It's {_clock_time(now(None))}."

    def get_time_in_place(args: PlaceTimeArgs) -> str:
        try:
            current = now(ZoneInfo(args.timezone))
        except (ZoneInfoNotFoundError, ValueError) as error:
            raise ToolError("I don't know that time zone.") from error
        place = args.timezone.split("/")[-1].replace("_", " ")
        return f"It's {_clock_time(current)} on {current:%A} in {place}."

    def get_date(args: DateArgs) -> str:
        current = now(None)
        return f"Today is {current:%A}, {current:%B} {current.day}, {current.year}."

    def get_panel() -> Mapping[str, Any]:
        return {"now": now(None).astimezone().isoformat(timespec="seconds")}

    return Plugin(
        name="clock",
        tools=(
            Tool("get_time", "Get the user's current local time.", TimeArgs, get_time),
            Tool(
                "get_time_in_place",
                "Get the current time in another city or country.",
                PlaceTimeArgs,
                get_time_in_place,
            ),
            Tool("get_date", "Get today's date.", DateArgs, get_date),
        ),
        intents=(
            Intent("get_time", _TIME_PHRASES, lambda match: {}),
            Intent("get_date", _DATE_PHRASES, lambda match: {}),
            Intent("get_time_in_place", _PLACE_PHRASES, _place_args),
        ),
        examples=(
            Examples("get_time", _TIME_EXAMPLES, _now_args),
            Examples("get_date", _DATE_EXAMPLES, _now_args),
        ),
        panels=(Panel("clock", "Time", "clock", get_panel),),
    )


def create_plugin(context: PluginContext) -> Plugin:
    return build_plugin(datetime.now)
