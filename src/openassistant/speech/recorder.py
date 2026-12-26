"""Record one spoken command, from the wake word to the end of speech."""

from collections.abc import Sequence

import numpy as np

from openassistant.contracts import (
    FRAME_SAMPLES,
    SAMPLE_RATE,
    FrameSource,
    Pcm,
    VoiceActivityDetector,
)

_READ_TIMEOUT = 1.0
_SPEECH_FRAMES_TO_START = 8
_SILENT_FRAMES_TO_FORGET = 10


class UtteranceRecorder:
    """Uses voice activity to decide where a command ends.

    Time is measured in samples of audio read, not by the clock.
    """

    def __init__(
        self,
        vad: VoiceActivityDetector,
        *,
        start_timeout: float = 4.0,
        end_silence: float = 0.8,
        max_seconds: float = 15.0,
        threshold: float = 0.5,
    ) -> None:
        self._vad = vad
        self._start_timeout = round(start_timeout * SAMPLE_RATE)
        self._end_silence = round(end_silence * SAMPLE_RATE)
        self._max_samples = round(max_seconds * SAMPLE_RATE)
        self._threshold = threshold

    def record(self, source: FrameSource, preroll: Sequence[Pcm]) -> Pcm | None:
        """Return the preroll and everything read after it, or None if nobody spoke."""
        self._vad.reset()
        frames = list(preroll)
        recorded = sum(len(frame) for frame in frames)
        elapsed = 0
        silence = 0  # length of the current run of silence
        speech_frames = 0
        started = False

        while True:
            frame = source.read(timeout=_READ_TIMEOUT)
            if frame is None:
                elapsed += round(_READ_TIMEOUT * SAMPLE_RATE)
                silence += round(_READ_TIMEOUT * SAMPLE_RATE)
            else:
                frames.append(frame)
                recorded += len(frame)
                elapsed += FRAME_SAMPLES
                if self._vad.speech_probability(frame) >= self._threshold:
                    silence = 0
                    speech_frames += 1
                    started = started or speech_frames >= _SPEECH_FRAMES_TO_START
                else:
                    silence += FRAME_SAMPLES

            if started:
                if silence >= self._end_silence or recorded >= self._max_samples:
                    return np.concatenate(frames)
            else:
                if silence >= _SILENT_FRAMES_TO_FORGET * FRAME_SAMPLES:
                    speech_frames = 0
                if elapsed >= self._start_timeout:
                    return None
