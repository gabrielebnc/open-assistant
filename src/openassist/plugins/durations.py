"""Reading and writing durations in words."""

import itertools
import re

_UNITS = {"hour": 3600, "minute": 60, "second": 1}
_SHORT_UNITS = {"hr": "hour", "min": "minute", "sec": "second"}
_ONES = [
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
]
_TENS = ["twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
_NUMBER = (
    rf"\d+(?:\.\d+)?|(?:{'|'.join(_TENS)})(?: (?:{'|'.join(_ONES[:9])}))?"
    rf"|{'|'.join(sorted(_ONES, key=len, reverse=True))}|half an?|half|an?"
)
_TERM = re.compile(
    rf"(?P<number>{_NUMBER})(?P<half_before_unit> and a half)?"
    r" (?P<unit>hour|minute|second|hr|min|sec)s?\b"
    rf"(?P<half_after_unit> and a half)?(?: and |, | |$)"
)
_WORD_VALUES = {word: value for value, word in enumerate(_ONES, start=1)} | {
    word: tens * 10 for tens, word in enumerate(_TENS, start=2)
}


def _number_value(number: str) -> float:
    if number in ("a", "an"):
        return 1
    if number.startswith("half"):
        return 0.5
    if number[0].isdigit():
        return float(number)
    return sum(_WORD_VALUES[word] for word in number.split())


def parse_duration(text: str) -> int | None:
    """Return the seconds in a phrase such as "an hour and a half", or None."""
    total = 0.0
    position = 0
    while position < len(text):
        term = _TERM.match(text, position)
        if term is None:
            return None
        value = _number_value(term["number"])
        if term["half_before_unit"] or term["half_after_unit"]:
            value += 0.5
        unit = _SHORT_UNITS.get(term["unit"], term["unit"])
        total += value * _UNITS[unit]
        position = term.end()
    return round(total) or None


def split_duration(text: str) -> tuple[int, str, str] | None:
    """Return the seconds in the only duration inside a sentence, and the words before and after.

    None means that the sentence holds no duration, or several.
    """
    terms = list(re.finditer(rf"(?<!\S){_TERM.pattern}", text))
    if not terms or any(
        before.end() != after.start() for before, after in itertools.pairwise(terms)
    ):
        return None
    start, end = terms[0].start(), terms[-1].end()
    seconds = parse_duration(text[start:end].removesuffix(" ").removesuffix(" and"))
    if seconds is None:
        return None
    return seconds, text[:start].strip(), text[end:].strip()


def format_duration(seconds: int) -> str:
    """Say a number of seconds as hours, minutes and seconds."""
    parts = []
    for unit, size in _UNITS.items():
        count, seconds = divmod(seconds, size)
        if count:
            parts.append(f"{count} {unit}{'' if count == 1 else 's'}")
    if not parts:
        return "0 seconds"
    if len(parts) == 1:
        return parts[0]
    return f"{', '.join(parts[:-1])} and {parts[-1]}"
