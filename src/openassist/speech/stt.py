"""Speech to text with whisper.cpp."""

import re
from pathlib import Path

import numpy as np

from openassist.contracts import SAMPLE_RATE, Pcm

# Whisper ignores very short audio, so shorter input is padded to this length.
_MIN_SAMPLES = int(1.25 * SAMPLE_RATE)
_MARKERS = re.compile(r"\[[^\]]*\]|\([^)]*\)")


def clean_transcript(text: str) -> str:
    """Remove Whisper's markers, such as `[BLANK_AUDIO]`, and extra whitespace."""
    return " ".join(_MARKERS.sub("", text).split())


class WhisperTranscriber:
    """A `Transcriber` backed by a local Whisper model."""

    def __init__(self, model: str, models_dir: Path) -> None:
        from pywhispercpp.model import Model

        models_dir.mkdir(parents=True, exist_ok=True)
        # Downloads the model if it is missing.
        self._model = Model(
            model,
            models_dir=str(models_dir),
            redirect_whispercpp_logs_to=None,
            print_progress=False,
            print_realtime=False,
        )

    def transcribe(self, samples: Pcm) -> str:
        if samples.size == 0:
            return ""
        audio = (samples / 32768).astype(np.float32)
        if audio.size < _MIN_SAMPLES:
            audio = np.pad(audio, (0, _MIN_SAMPLES - audio.size))
        segments = self._model.transcribe(audio)
        return clean_transcript(" ".join(segment.text for segment in segments))
