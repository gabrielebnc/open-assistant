"""The voice interface: wait for the wake word, hold a conversation, speak announcements."""

import logging
import queue
import threading
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from openassistant.contracts import (
    AudioClip,
    AudioPlayer,
    FrameSource,
    Pcm,
    Synthesizer,
    Transcriber,
    WakeWordDetector,
)
from openassistant.speech.recorder import UtteranceRecorder

logger = logging.getLogger(__name__)

_READ_TIMEOUT = 0.1
_PREROLL_FRAMES = 10  # about 0.3 s, so that the first word is not lost
_ANNOUNCEMENT_PLAYS = 3
_REPEAT_SECONDS = 5.0
_ERROR_REPLY = "Sorry, something went wrong."


@dataclass(slots=True)
class _Announcement:
    text: str
    due: float
    plays_left: int = _ANNOUNCEMENT_PLAYS


def _ignore_status(status: str) -> None:
    return None


def _ignore_listening(is_listening: bool) -> None:
    return None


class VoiceLoop:
    """Connects the speech parts to `respond`. Only `announce` may be called from other threads."""

    def __init__(
        self,
        *,
        source: FrameSource,
        wake: WakeWordDetector,
        recorder: UtteranceRecorder,
        transcriber: Transcriber,
        synthesizer: Synthesizer,
        player: AudioPlayer,
        respond: Callable[[str], str],
        heard_chime: AudioClip,
        alert_chime: AudioClip,
        on_status: Callable[[str], None] = _ignore_status,
        on_listening: Callable[[bool], None] = _ignore_listening,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._source = source
        self._wake = wake
        self._recorder = recorder
        self._transcriber = transcriber
        self._synthesizer = synthesizer
        self._player = player
        self._respond = respond
        self._heard_chime = heard_chime
        self._alert_chime = alert_chime
        self._on_status = on_status
        self._on_listening = on_listening
        self._clock = clock
        self._incoming: queue.Queue[str] = queue.Queue()
        self._pending: list[_Announcement] = []
        self._preroll: deque[Pcm] = deque(maxlen=_PREROLL_FRAMES)

    def announce(self, text: str) -> None:
        """Speak `text` as soon as the loop is free. Safe to call from any thread."""
        self._incoming.put(text)

    def say(self, text: str) -> None:
        """Speak `text`, returning when it has been spoken.

        The next part is prepared while one is played, so a long reply starts soon.
        """
        if not text:
            return
        clips = self._synthesizer.synthesize(text)
        clip = next(clips, None)
        with ThreadPoolExecutor(max_workers=1) as worker:
            while clip is not None:
                upcoming = worker.submit(next, clips, None)
                self._player.play(clip)
                clip = upcoming.result()

    def run(self, stop: threading.Event) -> None:
        self._on_status("Ready")
        while not stop.is_set():
            self.step()

    def step(self) -> None:
        """Speak one due announcement, or else process one frame of audio."""
        self._collect_announcements()
        now = self._clock()
        due = [announcement for announcement in self._pending if announcement.due <= now]
        if due:
            self._play_announcement(min(due, key=lambda announcement: announcement.due))
            return

        frame = self._source.read(timeout=_READ_TIMEOUT)
        if frame is None:
            return
        self._preroll.append(frame)
        if self._wake.detect(frame):
            self._converse()

    def _collect_announcements(self) -> None:
        while True:
            try:
                text = self._incoming.get_nowait()
            except queue.Empty:
                return
            self._pending.append(_Announcement(text, due=self._clock()))

    def _play_announcement(self, announcement: _Announcement) -> None:
        try:
            self._player.play(self._alert_chime)
            self.say(announcement.text)
        except Exception:
            logger.exception("Could not announce %r", announcement.text)
            self._pending.remove(announcement)
        else:
            announcement.plays_left -= 1
            if announcement.plays_left:
                announcement.due = self._clock() + _REPEAT_SECONDS
            else:
                self._pending.remove(announcement)
        finally:
            self._discard_audio()

    def _converse(self) -> None:
        # Speaking to the assistant silences the announcements the user has already heard.
        self._pending = [a for a in self._pending if a.plays_left == _ANNOUNCEMENT_PLAYS]
        try:
            self._exchange()
        except Exception:
            logger.exception("The conversation failed")
            try:
                self.say(_ERROR_REPLY)
            except Exception:
                logger.exception("Could not report the failure")
        finally:
            self._discard_audio()

    def _exchange(self) -> None:
        """Record one command and speak the reply to it."""
        self._on_status("Listening")
        self._on_listening(True)
        try:
            samples = self._recorder.record(self._source, list(self._preroll))
        finally:
            self._on_listening(False)
        if samples is None:
            return
        self._player.play(self._heard_chime)
        text = self._transcriber.transcribe(samples)
        if not text:
            return
        self._on_status(f"You: {text}")
        reply = self._respond(text)
        if reply:
            self._on_status(f"Assistant: {reply}")
            self.say(reply)

    def _discard_audio(self) -> None:
        """Forget what the microphone heard, so the assistant does not hear itself."""
        self._source.clear()
        self._preroll.clear()
        self._wake.reset()
