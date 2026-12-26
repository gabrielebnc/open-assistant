"""The tier that answers fixed phrases without the LLM."""

import re
from collections.abc import Callable

from openassistant.contracts import Exchange, ToolError
from openassistant.registry import ToolRegistry

_PUNCTUATION = re.compile(r'(?<!\d)\.|\.(?!\d)|[,!?;:"]')
_WAKE_PHRASE = re.compile(r"^(?:(?:hey|ok|okay) )?(?:jarvis|mycroft|nabu|alexa)\b")
_LEADING_FILLER = re.compile(r"^(?:please|can you|could you|would you|will you)(?= |$)")
_TRAILING_FILLER = re.compile(r"(?<![^ ])(?:please|thanks|thank you|right now|now)$")

# The same, for text that keeps its capitals and commas.
_SPOKEN_TO = re.compile(
    r"(?:(?:hey|ok|okay)[, ]+)?(?:jarvis|mycroft|nabu|alexa)\b[,.!?:; ]*", re.IGNORECASE
)
_POLITE_START = re.compile(r"(?:please|can you|could you|would you|will you)\b[, ]*", re.IGNORECASE)
_POLITE_END = re.compile(r"[, ]+(?:please|thanks|thank you|right now|now)$", re.IGNORECASE)
_END = " .,!?;:"


def normalize(text: str) -> str:
    """Reduce an utterance to the form that intent patterns match."""
    text = text.lower().replace("\u2019", "'").replace("-", " ")
    text = " ".join(_PUNCTUATION.sub(" ", text).split())
    text = _WAKE_PHRASE.sub("", text).strip()
    for filler in (_LEADING_FILLER, _TRAILING_FILLER):
        removed = 1
        while removed:
            text, removed = filler.subn("", text)
            text = text.strip()
    return text


def tidy(text: str) -> str:
    """Remove the wake phrase, polite words and final punctuation, and keep the rest as it is."""
    text = " ".join(text.replace("\u2019", "'").split()).strip(_END)
    text = text[match.end() :] if (match := _SPOKEN_TO.match(text)) else text
    while match := _POLITE_START.match(text):
        text = text[match.end() :]
    while match := _POLITE_END.search(text):
        text = text[: match.start()].rstrip(_END)
    return text


def _no_op(exchange: Exchange) -> None:
    return None


class IntentRouter:
    """A Responder that maps a whole utterance to one tool call."""

    def __init__(
        self, registry: ToolRegistry, on_answer: Callable[[Exchange], None] = _no_op
    ) -> None:
        self._registry = registry
        self._on_answer = on_answer

    def respond(self, text: str) -> str | None:
        utterance = normalize(text)
        if not utterance:
            return None
        original = tidy(text)
        for intent in self._registry.intents:
            match = intent.pattern.fullmatch(original if intent.keep_text else utterance)
            if match is None:
                continue
            arguments = intent.build_args(match)
            if arguments is None:
                continue
            try:
                reply = self._registry.call(intent.tool, arguments)
            except ToolError as error:
                return str(error)
            self._on_answer(Exchange(text, intent.tool, arguments, reply))
            return reply
        return None
