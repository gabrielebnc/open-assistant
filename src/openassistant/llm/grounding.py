"""Finds the parts of an answer that do not come from the sources the model was given."""

import re
import unicodedata

_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3})")
_CHECKED = re.compile(r"\d+(?:\.\d+)?|[A-Z][\w-]+")
_POSSESSIVE = re.compile(r"['\u2019]s\b")
# Words that are capitalized without being names, mostly at the start of a sentence.
_NOT_NAMES_TEXT = (
    "a according after an and as at based before both but by currently during each for from he her "
    "here his however i if in is it its later let many most no not of on one or our she since so "
    "some sorry that the their then there these they this those to today unfortunately was we "
    "what when where which while who with would yes you your also although check could maybe "
    "perhaps please probably though try unable"
)
_NOT_NAMES = frozenset(_NOT_NAMES_TEXT.split())


def _simplify(text: str) -> str:
    """Drop accents, thousands separators and possessives, so that spellings can be compared."""
    decomposed = unicodedata.normalize("NFKD", text)
    text = "".join(char for char in decomposed if not unicodedata.combining(char))
    return _POSSESSIVE.sub("", _THOUSANDS.sub("", text))


def unsupported(answer: str, sources: str) -> list[str]:
    """Return the names and numbers of `answer` that do not appear in `sources`."""
    known = _simplify(sources).lower()
    return [
        word
        for word in _CHECKED.findall(_simplify(answer))
        if word.lower() not in _NOT_NAMES and word.lower() not in known
    ]
