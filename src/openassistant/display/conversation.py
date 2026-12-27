"""The last things that were said, for a display. They are kept in memory only."""

import threading
from collections import deque
from collections.abc import Mapping
from typing import Any

from openassistant.contracts import Panel

_MESSAGES = 30


class Conversation:
    """Safe to use from any thread."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._messages: deque[dict[str, str]] = deque(maxlen=_MESSAGES)

    def add(self, speaker: str, text: str) -> None:
        with self._lock:
            self._messages.append({"speaker": speaker, "text": text})

    def panel(self) -> Panel:
        return Panel("conversation", "Conversation", "conversation", self._read)

    def _read(self) -> Mapping[str, Any]:
        with self._lock:
            return {"messages": list(self._messages)}
