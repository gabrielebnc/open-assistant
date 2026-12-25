"""The current time and date."""

import re
from collections.abc import Callable
from datetime import datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, Field

from openassist.contracts import Intent, Plugin, PluginContext, Tool, ToolError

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


class TimeArgs(BaseModel):
    timezone: str = Field(
        default="",
        description="IANA time zone such as Asia/Tokyo. Leave empty for the user's local time.",
    )


class DateArgs(BaseModel):
    pass


def build_plugin(now: Callable[[ZoneInfo | None], datetime]) -> Plugin:
    """Build the clock plugin around `now`, which returns the time in a zone or locally."""

    def get_time(args: TimeArgs) -> str:
        zone = None
        if args.timezone:
            try:
                zone = ZoneInfo(args.timezone)
            except (ZoneInfoNotFoundError, ValueError) as error:
                raise ToolError("I don't know that time zone.") from error
        current = now(zone)
        clock_time = f"{current.hour % 12 or 12}:{current.minute:02} {current:%p}"
        if zone is None:
            return f"It's {clock_time}."
        place = args.timezone.split("/")[-1].replace("_", " ")
        return f"It's {clock_time} on {current:%A} in {place}."

    def get_date(args: DateArgs) -> str:
        current = now(None)
        return f"Today is {current:%A}, {current:%B} {current.day}, {current.year}."

    return Plugin(
        name="clock",
        tools=(
            Tool("get_time", "Get the current time.", TimeArgs, get_time),
            Tool("get_date", "Get today's date.", DateArgs, get_date),
        ),
        intents=(
            Intent("get_time", _TIME_PHRASES, lambda match: {}),
            Intent("get_date", _DATE_PHRASES, lambda match: {}),
        ),
    )


def create_plugin(context: PluginContext) -> Plugin:
    return build_plugin(datetime.now)
