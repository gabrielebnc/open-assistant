"""Whether the assistant is listening to a command, for a display."""

from collections.abc import Mapping
from typing import Any

from openassistant.contracts import Panel


class Listening:
    """`is_on` may be set and read from different threads. `wake_word` is how it is said."""

    def __init__(self, wake_word: str) -> None:
        self._wake_word = wake_word
        self.is_on = False

    def panel(self) -> Panel:
        return Panel("listening", "Listening", "listening", self._read)

    def _read(self) -> Mapping[str, Any]:
        return {"listening": self.is_on, "wake_word": self._wake_word}
