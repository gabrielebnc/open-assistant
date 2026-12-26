import hashlib
import json
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import httpx
import numpy as np
import pytest

from openassistant.speech import kokoro
from openassistant.speech.kokoro import KokoroSynthesizer, download_kokoro
from openassistant.speech.phonemes import Phonemizer

VOICE_BYTES = 510 * 256 * 4


class Espeak:
    """Stands in for espeak-ng. It "pronounces" text as itself, one sentence per full stop."""

    languages: list[str] = []

    def phonemize(self, language: str, text: str) -> list[list[str]]:
        self.languages.append(language)
        return [list(f"{sentence.strip()}.") for sentence in text.split(".") if sentence.strip()]


class Session:
    """Stands in for the model. The sound is as many samples as there are symbols."""

    inputs: list[dict[str, Any]] = []
    sound: Callable[[int], np.ndarray] = staticmethod(lambda n: np.full(n, 0.5, np.float32))

    def __init__(self, path: str, providers: list[str]) -> None:
        if Path(path).read_bytes() == b"damaged":
            raise RuntimeError("INVALID_PROTOBUF")

    def run(self, names: None, inputs: dict[str, Any]) -> list[np.ndarray]:
        self.inputs.append(inputs)
        return [Session.sound(inputs["input_ids"].shape[1])[np.newaxis]]


@pytest.fixture(autouse=True)
def libraries(monkeypatch: pytest.MonkeyPatch) -> None:
    espeak = ModuleType("piper_tts.phonemize_espeak")
    vars(espeak).update(EspeakPhonemizer=Espeak, ESPEAK_LOCK=threading.Lock())
    onnxruntime = ModuleType("onnxruntime")
    vars(onnxruntime).update(InferenceSession=Session)
    monkeypatch.setitem(sys.modules, "piper_tts", ModuleType("piper_tts"))
    monkeypatch.setitem(sys.modules, "piper_tts.phonemize_espeak", espeak)
    monkeypatch.setitem(sys.modules, "onnxruntime", onnxruntime)
    monkeypatch.setattr(Espeak, "languages", [])
    monkeypatch.setattr(Session, "inputs", [])


def write_files(directory: Path, model: bytes = b"model") -> None:
    symbols = {symbol: index for index, symbol in enumerate("$ .abcdefghijklmnopqrstuvwxyzAIɔɹˌ")}
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "model.onnx").write_bytes(model)
    (directory / "tokenizer.json").write_text(json.dumps({"model": {"vocab": symbols}}))
    # Every style holds its own row number, so that the choice of the row is visible.
    styles = np.repeat(np.arange(510, dtype=np.float32), 256)
    (directory / "af_heart.bin").write_bytes(styles.tobytes())


@pytest.mark.parametrize(
    ("espeak", "american", "british"),
    [
        ("bɚɹˈɑːk oʊbˈɑːmə.", "bəɹˈɑk Obˈɑmə.", None),
        ("bəɹˈɑːk əʊbˈɑːmə.", None, "bəɹˈɑːk Qbˈɑːmə."),
        ("tʃˈaɪld dʒˈɔɪ ðeə", None, "ʧˈIld ʤˈY ðɛː"),
        ("bˈɜːd wˈɔːɾɚ", "bˈɜɹd wˈɔTəɹ", "bˈɜːd wˈɔːTəɹ"),
        ("sˈɜːʔn\u0329", "sˈɜɹtᵊn", "sˈɜːtᵊn"),
        # Only "I" as a word gets stress.
        ("aɪ sˈeɪ aɪm fˈaɪn, aɪ.", "ˌI sˈA ˌIm fˈIn, ˌI.", "ˌI sˈA ˌIm fˈIn, ˌI."),
        ("aɪdˈiə", "Idˈiə", "Idˈɪə"),
    ],
)
def test_phonemes_are_written_as_kokoro_knows_them(
    monkeypatch: pytest.MonkeyPatch, espeak: str, american: str | None, british: str | None
) -> None:
    monkeypatch.setattr(Espeak, "phonemize", lambda self, language, text: [list(espeak)])
    for expected, is_british in ((american, False), (british, True)):
        if expected is not None:
            assert Phonemizer(is_british).sentences("text") == [expected]


def test_a_clip_per_sentence(tmp_path: Path) -> None:
    write_files(tmp_path)
    first, second = "this sentence is long enough", "this one is also long enough"

    clips = list(KokoroSynthesizer("full", "af_heart", tmp_path).synthesize(f"{first}. {second}."))

    assert Espeak.languages == ["en-us"]
    assert [clip.sample_rate for clip in clips] == [24_000, 24_000]
    assert [clip.samples.dtype for clip in clips] == [np.int16, np.int16]
    assert clips[0].samples[0] == int(0.5 * 32767)
    ids = Session.inputs[0]["input_ids"]
    assert ids.dtype == np.int64
    assert ids[0, 0] == ids[0, -1] == 0
    symbols = len(first) + 1
    assert ids.shape == (1, symbols + 2)
    assert Session.inputs[0]["style"].tolist() == [[symbols - 1] * 256]
    assert Session.inputs[0]["speed"].tolist() == [1.0]


@pytest.mark.parametrize(
    ("text", "lengths"),
    [
        ("yes. no. i think that this is right. it is", [36, 6]),  # very short ones are joined
        ("a " * 500, [399, 399, 200]),  # a long one is cut between words
        ("yes 漢", [5]),  # symbols that Kokoro does not know are left out
        ("", []),
        ("漢", []),
    ],
)
def test_length_of_the_parts(tmp_path: Path, text: str, lengths: list[int]) -> None:
    write_files(tmp_path)

    clips = list(KokoroSynthesizer("full", "af_heart", tmp_path).synthesize(text))

    assert [call["input_ids"].shape[1] - 2 for call in Session.inputs] == lengths
    assert len(clips) == len(lengths)


def test_silence_around_the_speech_is_cut(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    write_files(tmp_path)
    second = np.zeros(24_000, np.float32)
    speech = np.full(24_000, -2.0, np.float32)  # too loud, so it is limited
    monkeypatch.setattr(Session, "sound", lambda n: np.concatenate([second, speech, second]))

    (clip,) = KokoroSynthesizer("full", "af_heart", tmp_path).synthesize("yes")

    assert len(clip.samples) == pytest.approx(24_000 * 1.25, abs=2)
    assert np.min(clip.samples) == -32767

    monkeypatch.setattr(Session, "sound", lambda n: second)
    assert list(KokoroSynthesizer("full", "af_heart", tmp_path).synthesize("yes")) == []


@pytest.mark.parametrize("damaged", ["model.onnx", "af_heart.bin", "tokenizer.json"])
def test_a_damaged_file_is_reported(tmp_path: Path, damaged: str) -> None:
    write_files(tmp_path)
    (tmp_path / damaged).write_bytes(b"damaged")

    with pytest.raises(OSError, match="damaged Kokoro file.*openassistant setup"):
        KokoroSynthesizer("full", "af_heart", tmp_path)


def sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def test_download_gets_only_what_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    requested: list[str] = []
    contents = {"model_quantized.onnx": b"small model", "tokenizer.json": b"{}"}
    monkeypatch.setattr(kokoro, "_SHA256", {k: sha256(v) for k, v in contents.items()})

    def handler(request: httpx.Request) -> httpx.Response:
        requested.append(request.url.path.split("/", 5)[5])
        name = request.url.path.rsplit("/", 1)[1]
        return httpx.Response(200, content=contents.get(name, bytes(VOICE_BYTES)))

    directory = tmp_path / "data" / "kokoro"
    transport = httpx.MockTransport(handler)
    download_kokoro("small", "am_michael", directory, transport)
    download_kokoro("small", "am_michael", directory, transport)
    download_kokoro("small", "bf_emma", directory, transport)

    assert requested == [
        "onnx/model_quantized.onnx",
        "voices/am_michael.bin",
        "tokenizer.json",
        "voices/bf_emma.bin",
    ]
    assert sorted(path.name for path in directory.iterdir()) == [
        "am_michael.bin",
        "bf_emma.bin",
        "model_quantized.onnx",
        "tokenizer.json",
    ]
    assert (directory / "model_quantized.onnx").read_bytes() == b"small model"


def not_found(request: httpx.Request) -> httpx.Response:
    return httpx.Response(404 if "/voices/" in request.url.path else 500)


def no_network(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError("no network")


@pytest.mark.parametrize(
    ("present", "handler", "message"),
    [
        (("model.onnx",), not_found, "There is no Kokoro voice called af_nope"),
        ((), not_found, "The download of Kokoro failed: .*500"),
        ((), no_network, "The download of Kokoro failed: no network"),
        ((), lambda request: httpx.Response(200, content=b"x"), "model.onnx is damaged"),
        (
            ("model.onnx",),
            lambda request: httpx.Response(200, content=b"x"),
            "af_nope.bin is damaged",
        ),
    ],
)
def test_failed_download_leaves_nothing(
    tmp_path: Path,
    present: tuple[str, ...],
    handler: Callable[[httpx.Request], httpx.Response],
    message: str,
) -> None:
    for name in present:
        (tmp_path / name).touch()

    with pytest.raises(OSError, match=message):
        download_kokoro("full", "af_nope", tmp_path, httpx.MockTransport(handler))

    assert [path.name for path in tmp_path.iterdir()] == list(present)
