"""Microphone capture."""

import contextlib
import logging
import queue
from types import TracebackType
from typing import Any, Self

from openassistant.contracts import FRAME_SAMPLES, SAMPLE_RATE, Pcm

logger = logging.getLogger(__name__)

_MAX_FRAMES = 320  # about 10 s


class MicrophoneSource:
    """A `FrameSource` fed by the default input device while the context is open."""

    def __init__(self) -> None:
        self._frames: queue.Queue[Pcm] = queue.Queue(maxsize=_MAX_FRAMES)
        self._stream: Any = None

    def __enter__(self) -> Self:
        import sounddevice

        stream = sounddevice.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="int16",
            blocksize=FRAME_SAMPLES,
            callback=self._callback,
        )
        try:
            stream.start()
        except BaseException:
            stream.close()
            raise
        self._stream = stream
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if self._stream is None:
            return
        stream, self._stream = self._stream, None
        try:
            stream.stop()
        finally:
            stream.close()

    def _callback(self, indata: Pcm, frames: int, time: object, status: object) -> None:
        """Queue one block. Runs on the audio thread, so it must never block."""
        if status:
            logger.debug("Microphone status: %s", status)
        frame = indata[:, 0].copy()  # the buffer is reused after the callback returns
        while True:
            try:
                self._frames.put_nowait(frame)
                return
            except queue.Full:
                with contextlib.suppress(queue.Empty):
                    self._frames.get_nowait()

    def read(self, timeout: float) -> Pcm | None:
        try:
            return self._frames.get(timeout=timeout)
        except queue.Empty:
            return None

    def clear(self) -> None:
        while True:
            try:
                self._frames.get_nowait()
            except queue.Empty:
                return
