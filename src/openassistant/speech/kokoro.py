"""Text to speech with Kokoro."""

import hashlib
import json
import textwrap
from collections.abc import Iterator
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Literal

import httpx
import numpy as np
from numpy.typing import NDArray

from openassistant.contracts import AudioClip
from openassistant.speech.phonemes import Phonemizer

KokoroModel = Literal["full", "small"]

# Kokoro-82M v1.0 (Apache-2.0), converted to ONNX.
_BASE_URL = (
    "https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/"
    "1939ad2a8e416c0acfeecc08a694d14ef25f2231"
)
_MODELS = {"full": "model.onnx", "small": "model_quantized.onnx"}
_SHA256 = {
    "model.onnx": "8fbea51ea711f2af382e88c833d9e288c6dc82ce5e98421ea61c058ce21a34cb",
    "model_quantized.onnx": "fbae9257e1e05ffc727e951ef9b9c98418e6d79f1c9b6b13bd59f5c9028a1478",
    "tokenizer.json": "77a02c8e164413299b4b4c403b14f8e0e1c1b727db4d46a09d6327b861060a34",
}
_DOWNLOAD_TIMEOUT = 60.0
_SAMPLE_RATE = 24_000
_STYLE_SHAPE = (510, 1, 256)  # one style per number of phonemes
_STYLE_BYTES = 510 * 256 * 4
_MAX_PHONEMES = 400  # the limit is 510, but Kokoro hurries through long texts
_MIN_PHONEMES = 20  # Kokoro is worse at very short texts
_SILENCE = 0.01
_LEAD_SECONDS = 0.05
_PAUSE_SECONDS = 0.2


def kokoro_files(model: KokoroModel, voice: str, directory: Path) -> tuple[Path, Path, Path]:
    """Where the model, the voice and the phoneme symbols are kept."""
    return directory / _MODELS[model], directory / f"{voice}.bin", directory / "tokenizer.json"


def download_kokoro(
    model: KokoroModel,
    voice: str,
    directory: Path,
    transport: httpx.BaseTransport | None = None,
) -> None:
    """Download the files that are missing. Raises OSError when that fails."""
    addresses = (f"onnx/{_MODELS[model]}", f"voices/{voice}.bin", "tokenizer.json")
    files = kokoro_files(model, voice, directory)
    missing = [(a, path) for a, path in zip(addresses, files, strict=True) if not path.is_file()]
    if not missing:
        return
    directory.mkdir(parents=True, exist_ok=True)
    with (
        TemporaryDirectory(prefix=".download-", dir=directory) as temporary,
        httpx.Client(
            transport=transport, timeout=_DOWNLOAD_TIMEOUT, follow_redirects=True
        ) as client,
    ):
        for address, path in missing:
            partial = Path(temporary) / path.name
            try:
                digest = _fetch(client, f"{_BASE_URL}/{address}", partial)
            except httpx.HTTPStatusError as error:
                if error.response.status_code == 404 and address.startswith("voices/"):
                    raise OSError(f"There is no Kokoro voice called {voice}") from error
                raise OSError(f"The download of Kokoro failed: {error}") from error
            except httpx.HTTPError as error:
                raise OSError(f"The download of Kokoro failed: {error}") from error
            expected = _SHA256.get(path.name)
            if digest != expected if expected else partial.stat().st_size != _STYLE_BYTES:
                raise OSError(f"The download of Kokoro failed: {path.name} is damaged")
            partial.replace(path)


def _fetch(client: httpx.Client, url: str, path: Path) -> str:
    """Save the content of `url` in `path` and return its SHA-256."""
    digest = hashlib.sha256()
    with client.stream("GET", url) as response, path.open("wb") as file:
        response.raise_for_status()
        for part in response.iter_bytes():
            digest.update(part)
            file.write(part)
    return digest.hexdigest()


class KokoroSynthesizer:
    """A `Synthesizer` backed by a local Kokoro model and one of its English voices."""

    def __init__(self, model: KokoroModel, voice: str, directory: Path) -> None:
        import onnxruntime

        self._phonemizer = Phonemizer(british=voice.startswith("b"))
        download_kokoro(model, voice, directory)
        model_path, voice_path, tokenizer_path = kokoro_files(model, voice, directory)
        try:
            vocabulary = json.loads(tokenizer_path.read_text(encoding="utf-8"))["model"]["vocab"]
            self._symbols: dict[str, int] = vocabulary
            self._styles = np.fromfile(voice_path, dtype=np.float32).reshape(_STYLE_SHAPE)
            self._session: Any = onnxruntime.InferenceSession(
                str(model_path), providers=["CPUExecutionProvider"]
            )
        except Exception as error:  # onnxruntime does not export the types it raises
            raise OSError(
                f"{directory} has a damaged Kokoro file. Delete that folder and run: "
                "openassistant setup"
            ) from error

    def synthesize(self, text: str) -> Iterator[AudioClip]:
        for phonemes in self._parts(text):
            samples = _trim(self._speak(phonemes))
            if samples.size:
                scaled = np.clip(samples, -1.0, 1.0) * np.iinfo(np.int16).max
                yield AudioClip(scaled.astype(np.int16), _SAMPLE_RATE)

    def _parts(self, text: str) -> list[str]:
        """The phonemes of each sentence, with a very short one joined to the next."""
        parts: list[str] = []
        for sentence in self._phonemizer.sentences(text):
            known = "".join(symbol for symbol in sentence if symbol in self._symbols)
            if parts and len(parts[-1]) < _MIN_PHONEMES:
                parts[-1] += f" {known}"
            else:
                parts.append(known)
        return [
            piece
            for part in parts
            for piece in textwrap.wrap(part, _MAX_PHONEMES, break_on_hyphens=False)
            if any(symbol.isalpha() for symbol in piece)
        ]

    def _speak(self, phonemes: str) -> NDArray[np.float32]:
        ids = [self._symbols[symbol] for symbol in phonemes]
        (waveform, *_) = self._session.run(
            None,
            {
                "input_ids": np.array([[0, *ids, 0]], dtype=np.int64),
                "style": self._styles[len(ids) - 1],
                "speed": np.ones(1, dtype=np.float32),
            },
        )
        return np.asarray(waveform, dtype=np.float32).ravel()


def _trim(samples: NDArray[np.float32]) -> NDArray[np.float32]:
    """Cut the silence around the speech, and leave a short pause after it."""
    loud = np.flatnonzero(np.abs(samples) > _SILENCE)
    if not loud.size:
        return samples[:0]
    start = max(0, loud[0] - round(_LEAD_SECONDS * _SAMPLE_RATE))
    return samples[start : loud[-1] + round(_PAUSE_SECONDS * _SAMPLE_RATE)]
