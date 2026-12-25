"""The tier that answers fixed phrases without the LLM."""

import re

from openassist.contracts import ToolError
from openassist.registry import ToolRegistry

_PUNCTUATION = re.compile(r'(?<!\d)\.|\.(?!\d)|[,!?;:"]')
_WAKE_PHRASE = re.compile(r"^(?:(?:hey|ok|okay) )?(?:jarvis|mycroft|nabu|alexa)\b")
_LEADING_FILLER = re.compile(r"^(?:please|can you|could you|would you|will you)(?= |$)")
_TRAILING_FILLER = re.compile(r"(?<![^ ])(?:please|thanks|thank you|right now|now)$")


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


class IntentRouter:
    """A Responder that maps a whole utterance to one tool call."""

    def __init__(self, registry: ToolRegistry) -> None:
        self._registry = registry

    def respond(self, text: str) -> str | None:
        utterance = normalize(text)
        if not utterance:
            return None
        for intent in self._registry.intents:
            match = intent.pattern.fullmatch(utterance)
            if match is None:
                continue
            arguments = intent.build_args(match)
            if arguments is None:
                continue
            try:
                return self._registry.call(intent.tool, arguments)
            except ToolError as error:
                return str(error)
        return None
