"""Turn model output into text that can be spoken."""

import re

_THINK = re.compile(r"<think>.*?(?:</think>|\Z)", re.DOTALL)
# The address may hold one level of parentheses, as in Wikipedia links.
_LINK = re.compile(r"\[([^\]]*)\]\((?:[^()]|\([^()]*\))*\)")
# Punctuation after an address belongs to the sentence, so it stays.
_URL = re.compile(r"\(https?://[^\s()]+\)|https?://[^\s<>]*[^\s<>.,;:!?)\]\"'*`]")
# At most two digits, so that a sentence starting with a year is not taken for a list item.
_LINE_MARKERS = re.compile(r"^[ \t]*(?:(?:(?:[-*+•]|\d{1,2}[.)])[ \t]+|#+[ \t]*))+", re.MULTILINE)
# Opening or closing emphasis, but not "2 * 3" or "snake_case".
_EMPHASIS = re.compile(r"(?<![\w*])[*_]+(?=[^\s*_])|(?<=[^\s*_])[*_]+(?![\w*])")


def clean_for_speech(text: str) -> str:
    """Remove reasoning, addresses and markdown, and return a single line."""
    text = _THINK.sub(" ", text)
    text = _LINK.sub(r"\1", text)
    text = _URL.sub("", text)
    text = _LINE_MARKERS.sub("", text)
    text = text.replace("`", "")
    text = _EMPHASIS.sub("", text)
    return " ".join(text.split())
