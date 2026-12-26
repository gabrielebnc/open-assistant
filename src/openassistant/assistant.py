"""The central manager: passes each request through the tiers of understanding."""

import logging
from collections.abc import Callable, Sequence

from openassistant.contracts import LLMUnavailableError, Responder
from openassistant.intents import normalize

logger = logging.getLogger(__name__)

SILENCING_PHRASES = frozenset({"stop", "cancel", "never mind", "nevermind", "be quiet"})
NOT_UNDERSTOOD = "Sorry, I can't help with that."
LLM_UNAVAILABLE = "I can't reach my language model right now."
FAILED = "Sorry, something went wrong."


def _no_op(speaker: str, text: str) -> None:
    return None


class Assistant:
    """Answers a request with the first tier that can. It never raises for a failed request."""

    def __init__(
        self,
        responders: Sequence[Responder],
        on_message: Callable[[str, str], None] = _no_op,
    ) -> None:
        self._responders = tuple(responders)
        self._on_message = on_message

    def handle(self, text: str) -> str:
        """Return the reply to speak, or an empty string to say nothing.

        `on_message` gets the speaker, "user" or "assistant", and what was said.
        """
        self._on_message("user", text)
        reply = self._answer(text)
        if reply:
            self._on_message("assistant", reply)
        return reply

    def _answer(self, text: str) -> str:
        try:
            utterance = normalize(text)
            if not utterance or utterance in SILENCING_PHRASES:
                return ""
            for responder in self._responders:
                reply = responder.respond(text)
                if reply is not None:
                    return reply
        except LLMUnavailableError as error:
            logger.warning("%s", error)
            return LLM_UNAVAILABLE
        except Exception:
            logger.exception("Could not handle a request")
            return FAILED
        return NOT_UNDERSTOOD
