"""Opens the display window as a program of its own."""

import logging
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from importlib.util import find_spec
from pathlib import Path

logger = logging.getLogger(__name__)

WINDOW_MISSING = "The display window is not installed. Run: pip install 'openassistant[window]'"
_CLOSE_SECONDS = 3.0


@contextmanager
def window(url: str, layout: Path) -> Iterator[None]:
    """Show the panels at `url` while the context is open. The user may close the window earlier."""
    if find_spec("PySide6") is None:
        logger.warning(WINDOW_MISSING)
        yield
        return
    command = [sys.executable, "-m", "openassistant.window.main", url, str(layout)]
    # In its own session, so that Ctrl-C only reaches the assistant, which then closes the window.
    process = subprocess.Popen(command, stdin=subprocess.DEVNULL, start_new_session=True)
    try:
        yield
    finally:
        process.terminate()
        try:
            process.wait(_CLOSE_SECONDS)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
