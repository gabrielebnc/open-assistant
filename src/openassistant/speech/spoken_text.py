"""Rewrites text so that a speech engine reads it as a person would."""

import re
from collections.abc import Iterator, Mapping

from openassistant.contracts import AudioClip, Synthesizer

_ABBREVIATIONS = {
    "Mr.": "Mister",
    "Mrs.": "Missus",
    "Ms.": "Miz",
    "Dr.": "Doctor",
    "Prof.": "Professor",
    "vs.": "versus",
}
_ABBREVIATION = re.compile(r"\b(?:Mr|Mrs|Ms|Dr|Prof|vs)\.(?=\s)")
_FULL_HOUR = re.compile(r"(?<![\d:])(\d{1,2}):00(?!\d|:\d)(\s*[ap]\.?m\b)?", re.IGNORECASE)
_EARLY_MINUTE = re.compile(r"(?<![\d:])(\d{1,2}):0([1-9])(?!\d|:\d)")
_CURRENCIES = {"$": "dollar", "€": "euro", "£": "pound"}
_SCALES = {
    "k": "thousand",
    "m": "million",
    "b": "billion",
    "bn": "billion",
    "t": "trillion",
    "tn": "trillion",
}
# An amount with other letters after it, such as "$5USD", is left as it is.
_MONEY = re.compile(
    r"([$€£])(\d+(?:,\d{3})*)(?:\.(\d+))?"
    r"(?: ?(thousand|million|billion|trillion)\b|(k|m|bn?|tn?)\b)?(?!\w|[.,]\d)",
    re.IGNORECASE,
)
_YEAR = re.compile(r"(?<![\d.,:$€£])\b(1[1-9])(\d\d)\b(?![.,:]\d|%)")


class SpokenText:
    """A `Synthesizer` that prepares the text for another one.

    `pronunciations` maps words to how they are spelled for the engine, in any capitalization.
    """

    def __init__(self, synthesizer: Synthesizer, pronunciations: Mapping[str, str]) -> None:
        self._synthesizer = synthesizer
        self._pronunciations = {word.lower(): spoken for word, spoken in pronunciations.items()}
        words = sorted(self._pronunciations, key=len, reverse=True)
        self._words = (
            re.compile(rf"(?<!\w)(?:{'|'.join(map(re.escape, words))})(?!\w)", re.IGNORECASE)
            if words
            else None
        )

    def synthesize(self, text: str) -> Iterator[AudioClip]:
        return self._synthesizer.synthesize(self.prepare(text))

    def prepare(self, text: str) -> str:
        if self._words:
            text = self._words.sub(lambda match: self._pronunciations[match[0].lower()], text)
        text = _ABBREVIATION.sub(lambda match: _ABBREVIATIONS[match[0]], text)
        text = _FULL_HOUR.sub(lambda match: match[1] + (match[2] or " o'clock"), text)
        text = _EARLY_MINUTE.sub(r"\1 oh \2", text)
        text = _YEAR.sub(_speak_year, text)
        return _MONEY.sub(_speak_money, text)


def _speak_money(match: re.Match[str]) -> str:
    symbol, amount, fraction, scale, short_scale = match.groups()
    unit = _CURRENCIES[symbol]
    if short_scale:
        scale = _SCALES[short_scale.lower()]
    if scale:
        return f"{amount}{f'.{fraction}' if fraction else ''} {scale} {unit}s"
    if fraction and len(fraction) != 2:
        return f"{amount}.{fraction} {unit}s"
    spoken = f"{amount} {unit}{'' if amount == '1' else 's'}"
    return f"{spoken} {int(fraction)}" if fraction and int(fraction) else spoken


def _speak_year(match: re.Match[str]) -> str:
    """Turn "1961" into "19 61" and "1905" into "19 oh 5". "1900" is read well as it is."""
    century, year = match.groups()
    if year == "00":
        return match[0]
    return f"{century} oh {year[1]}" if year[0] == "0" else f"{century} {year}"
