"""Turns a sentence into a vector that stands for its meaning, with a small local model."""

import hashlib
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import httpx
import numpy as np
from numpy.typing import NDArray

Vector = NDArray[np.float32]

# all-MiniLM-L6-v2 (Apache-2.0), the quantized file for ARM processors.
_BASE_URL = (
    "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/"
    "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
)
# For each file: where it is, and the SHA-256 of its content.
_FILES = {
    "model.onnx": (
        "onnx/model_qint8_arm64.onnx",
        "4278337fd0ff3c68bfb6291042cad8ab363e1d9fbc43dcb499fe91c871902474",
    ),
    "vocab.txt": (
        "vocab.txt",
        "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
    ),
}
_DOWNLOAD_TIMEOUT = 60.0
_TOKEN = re.compile(r"\w+|[^\w\s]")
_MAX_TOKENS = 128


def light_model_files(directory: Path) -> tuple[Path, ...]:
    """Where the files of the model are kept."""
    return tuple(directory / name for name in _FILES)


def light_model_is_ready(directory: Path) -> bool:
    """Whether every file is present and undamaged."""
    return all(
        path.is_file() and _digest(path.read_bytes()) == _FILES[path.name][1]
        for path in light_model_files(directory)
    )


def download_light_model(directory: Path, transport: httpx.BaseTransport | None = None) -> None:
    """Download the files unless they are ready. Raises OSError when that fails."""
    if light_model_is_ready(directory):
        return
    directory.mkdir(parents=True, exist_ok=True)
    with (
        TemporaryDirectory(prefix=".download-", dir=directory) as temporary,
        httpx.Client(
            transport=transport, timeout=_DOWNLOAD_TIMEOUT, follow_redirects=True
        ) as client,
    ):
        for name, (address, digest) in _FILES.items():
            try:
                content = client.get(f"{_BASE_URL}/{address}").raise_for_status().content
            except httpx.HTTPError as error:
                raise OSError(f"The download of the light model failed: {error}") from error
            if _digest(content) != digest:
                raise OSError(f"The download of the light model failed: {name} is damaged")
            path = Path(temporary) / name
            path.write_bytes(content)
            path.replace(directory / name)


def _digest(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


class SentenceEncoder:
    """Encodes sentences. Two sentences with a similar meaning get similar vectors."""

    def __init__(self, directory: Path) -> None:
        import onnxruntime

        self._vocabulary = {
            token: index
            for index, token in enumerate(
                (directory / "vocab.txt").read_text(encoding="utf-8").splitlines()
            )
        }
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 1
        self._session: Any = onnxruntime.InferenceSession(
            str(directory / "model.onnx"), options, providers=["CPUExecutionProvider"]
        )

    def encode(self, sentence: str) -> Vector:
        """Return a vector of length 1."""
        pieces = [piece for word in _TOKEN.findall(sentence.lower()) for piece in self._split(word)]
        tokens = ["[CLS]", *pieces[: _MAX_TOKENS - 2], "[SEP]"]
        ids = np.array([[self._vocabulary[token] for token in tokens]], dtype=np.int64)
        (states, *_) = self._session.run(
            None,
            {
                "input_ids": ids,
                "attention_mask": np.ones_like(ids),
                "token_type_ids": np.zeros_like(ids),
            },
        )
        mean = states[0].mean(axis=0)
        return np.asarray(mean / np.linalg.norm(mean), dtype=np.float32)

    def _split(self, word: str) -> list[str]:
        """Cut a word into the longest pieces that the model knows (WordPiece)."""
        pieces = []
        start = 0
        while start < len(word):
            for end in range(len(word), start, -1):
                piece = ("##" if start else "") + word[start:end]
                if piece in self._vocabulary:
                    pieces.append(piece)
                    start = end
                    break
            else:
                return ["[UNK]"]
        return pieces
