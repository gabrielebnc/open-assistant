"""The central manager: passes each request through the tiers of understanding."""

import logging
from collections.abc import Sequence

from openassist.contracts import LLMUnavailableError, Responder
from openassist.intents import normalize

logger = logging.getLogger(__name__)

SILENCING_PHRASES = frozenset({"stop", "cancel", "never mind", "nevermind", "be quiet"})
NOT_UNDERSTOOD = "Sorry, I can't help with that."
LLM_UNAVAILABLE = "I can't reach my language model right now."
FAILED = "Sorry, something went wrong."


class Assistant:
    """Answers a request with the first tier that can. It never raises for a failed request."""

    def __init__(self, responders: Sequence[Responder]) -> None:
        self._responders = tuple(responders)

    def handle(self, text: str) -> str:
        """Return the reply to speak, or an empty string to say nothing."""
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
