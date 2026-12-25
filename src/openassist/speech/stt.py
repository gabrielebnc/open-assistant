"""Speech to text with whisper.cpp."""

import re
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from openassist.contracts import SAMPLE_RATE, Pcm

# Whisper ignores very short audio, so shorter input is padded to this length.
_MIN_SAMPLES = int(1.25 * SAMPLE_RATE)
_GGML_MAGIC = b"lmgg"  # the first bytes of every Whisper model file
_MARKERS = re.compile(r"\[[^\]]*\]|\([^)]*\)")


def clean_transcript(text: str) -> str:
    """Remove Whisper's markers, such as `[BLANK_AUDIO]`, and extra whitespace."""
    return " ".join(_MARKERS.sub("", text).split())


def whisper_model_path(model: str, models_dir: Path) -> Path:
    """Where the file of a model is kept."""
    return models_dir / f"ggml-{model}.bin"


def _is_model_file(path: Path) -> bool:
    with path.open("rb") as file:
        return file.read(len(_GGML_MAGIC)) == _GGML_MAGIC


def _ensure_model(model: str, models_dir: Path) -> Path:
    """Return the model file, downloading it if it is missing.

    Whisper crashes the whole process when it uses a damaged or missing file. So a download gets
    its final name only when it is complete, and anything that is not a model is refused.
    """
    path = whisper_model_path(model, models_dir)
    if not path.exists():
        from pywhispercpp.utils import download_model

        models_dir.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".download-", dir=models_dir) as directory:
            downloaded = download_model(model, directory)
            if downloaded is None:
                raise ValueError(f"There is no Whisper model called {model}")
            if not _is_model_file(Path(downloaded)):
                raise OSError(f"The download of the Whisper model {model} failed. Try again later")
            Path(downloaded).replace(path)
    if not _is_model_file(path):
        raise OSError(f"{path} is not a Whisper model. Delete it and run: openassist setup")
    return path


class WhisperTranscriber:
    """A `Transcriber` backed by a local Whisper model."""

    def __init__(self, model: str, models_dir: Path) -> None:
        from pywhispercpp.model import Model

        self._model = Model(
            str(_ensure_model(model, models_dir)),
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
