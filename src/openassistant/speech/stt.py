"""Speech to text with whisper.cpp."""

import math
import os
import re
import struct
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from openassistant.contracts import SAMPLE_RATE, Pcm

# Whisper ignores very short audio, so shorter input is padded to this length.
_MIN_SAMPLES = int(1.25 * SAMPLE_RATE)
_GGML_MAGIC = b"lmgg"  # the first bytes of every Whisper model file
# For each number format of whisper.cpp: how many values a block holds, and its size in bytes.
_TENSOR_KINDS = {
    0: (1, 4),
    1: (1, 2),
    2: (32, 18),
    3: (32, 20),
    6: (32, 22),
    7: (32, 24),
    8: (32, 34),
}
_MARKERS = re.compile(r"\[[^\]]*\]|\([^)]*\)")


def clean_transcript(text: str) -> str:
    """Remove Whisper's markers, such as `[BLANK_AUDIO]`, and extra whitespace."""
    return " ".join(_MARKERS.sub("", text).split())


def whisper_model_path(model: str, models_dir: Path) -> Path:
    """Where the file of a model is kept."""
    return models_dir / f"ggml-{model}.bin"


def is_whisper_model(path: Path) -> bool:
    """Whether the file is a whole Whisper model. Reads the structure, not the numbers."""
    size = path.stat().st_size
    with path.open("rb") as file:

        def read(count: int) -> tuple[int, ...]:
            return struct.unpack(f"<{count}i", file.read(4 * count))

        try:
            if file.read(len(_GGML_MAGIC)) != _GGML_MAGIC:
                return False
            header = read(11)
            expected = 11 + 15 * header[4] + 24 * header[8]  # by audio and text layers
            mel_bands, mel_width = read(2)
            file.seek(4 * mel_bands * mel_width, os.SEEK_CUR)
            for _ in range(read(1)[0]):
                file.seek(read(1)[0], os.SEEK_CUR)  # one word of the vocabulary
            tensors = 0
            while file.tell() < size:
                dimensions, name_length, kind = read(3)
                values = math.prod(read(dimensions))
                block, block_bytes = _TENSOR_KINDS[kind]
                file.seek(name_length + values // block * block_bytes, os.SEEK_CUR)
                tensors += 1
        except (struct.error, KeyError, ValueError, OSError):
            return False
        return tensors == expected and file.tell() == size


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
            if not is_whisper_model(Path(downloaded)):
                raise OSError(f"The download of the Whisper model {model} failed. Try again later")
            Path(downloaded).replace(path)
    if not is_whisper_model(path):
        raise OSError(
            f"{path} is not a complete Whisper model. Delete it and run: openassistant setup"
        )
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
