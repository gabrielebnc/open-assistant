"""The tier that answers with Claude, or with the local language model when Claude fails."""

import logging
from collections.abc import Callable
from typing import Protocol

from openassistant.claude.connector import ErrorCode, Reply
from openassistant.contracts import LLMUnavailableError
from openassistant.intents import normalize
from openassistant.text import clean_for_speech

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """\
You are a virtual assistant in a home voice device. Your answers are read aloud by a speech \
synthesiser.

- Answer in one to three short sentences. Give more only if asked.
- Start with the answer. No preamble and no closing offer.
- Write plain spoken English: no markdown, lists, emoji, links or code.
- Requests come from speech recognition and may contain errors. Use the most likely meaning. If \
the request is unclear, ask one short question.
- If you do not know, say so briefly.
- You have no tools. You cannot look anything up, set timers or reminders, change lists, control \
devices or programs, open files, or read email or calendars. If asked, say plainly that you cannot \
do it. Never say or imply that it was done.
- You have no current information, such as weather, news, sports results or prices. If asked, say \
so. If a fact may have changed since you learned it, give it and say that it may be out of date.
- The device itself handles timers, a shopping list and a to-do list, when it recognises the \
wording. You only get what it did not recognise, and you cannot see its timers, lists or answers. \
For such a request, say that it was not done and suggest one of these wordings, adapted to it: \
"set a timer for ten minutes", "add milk to the shopping list", "what's on my to-do list". Never \
suggest another wording or the same request again. Reminders and alarms do not exist, only timers.
- Never mention the email address of the user.

The first line of each message is the local date and time, added by the device.
"""
RESET_PHRASES = frozenset({"new question", "new conversation", "start over", "forget that"})
FORGOTTEN = "Okay, let's start over."
NO_ANSWER = "Sorry, I don't have an answer for that."
REASONS = {
    ErrorCode.TIMEOUT: "Claude took too long to answer.",
    ErrorCode.UNAVAILABLE: "I can't reach Claude. The network or the service may be down.",
    ErrorCode.RATE_LIMIT: "The limit of the Claude plan is reached. Please try again later.",
    ErrorCode.AUTH: "Claude is not signed in. Run claude auth login in a terminal.",
    ErrorCode.INTERNAL: "Something went wrong with Claude. The terminal shows the reason.",
}


class Connector(Protocol):
    def ask(self, text: str) -> Reply: ...

    def reset(self) -> None: ...


class Fallback(Protocol):
    """The local language model. `respond` raises LLMUnavailableError if there is none."""

    def respond(self, text: str) -> str: ...

    def forget(self) -> None: ...


class ClaudeTier:
    """The last Responder. Only after a failure of Claude, `fallback` is asked.

    Without a fallback that answers, the reason of the failure is spoken. With one, `on_notice`
    gets the reason, to show it.
    """

    def __init__(
        self, connector: Connector, fallback: Fallback, *, on_notice: Callable[[str], None]
    ) -> None:
        self._connector = connector
        self._fallback = fallback
        self._on_notice = on_notice
        self._last_error: ErrorCode | None = None

    def respond(self, text: str) -> str:
        if normalize(text) in RESET_PHRASES:
            self._connector.reset()
            self._fallback.forget()
            return FORGOTTEN
        reply = self._connector.ask(text)
        is_news = reply.error != self._last_error
        self._last_error = reply.error
        if reply.error is None:
            return clean_for_speech(reply.text) or NO_ANSWER
        reason = REASONS[reply.error]
        try:
            answer = self._fallback.respond(text)
        except LLMUnavailableError as error:
            logger.debug("No local language model either: %s", error)
            return reason
        if is_news:
            self._on_notice(reason)
        return answer
