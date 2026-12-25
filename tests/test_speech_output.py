import re
import struct
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

from openassist.contracts import AudioClip, Pcm
from openassist.speech.player import SpeakerPlayer, tone
from openassist.speech.stt import WhisperTranscriber, clean_transcript, is_whisper_model
from openassist.speech.tts import PiperSynthesizer


def fake_module(monkeypatch: pytest.MonkeyPatch, name: str, **attributes: Any) -> None:
    module = ModuleType(name)
    for key, value in attributes.items():
        setattr(module, key, value)
    monkeypatch.setitem(sys.modules, name, module)


@dataclass
class Segment:
    text: str


@dataclass
class WhisperLog:
    segments: list[Segment] = field(default_factory=list)
    init: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    audio: list[np.ndarray] = field(default_factory=list)
    downloads: list[tuple[str, str]] = field(default_factory=list)
    download: Callable[[str, str], str | None] = lambda model, directory: write_model(
        model, directory, whisper_file()
    )


def ints(*values: int) -> bytes:
    return struct.pack(f"<{len(values)}i", *values)


def whisper_file(kind: int = 0, tensors: int = 11) -> bytes:
    """The smallest file with the structure of a Whisper model without audio and text layers."""
    header = b"lmgg" + ints(*[0] * 11) + ints(1, 2) + bytes(8) + ints(1) + ints(3) + b"the"
    data = {0: 4 * 64, 1: 2 * 64, 7: 2 * 24}[kind]
    return header + tensors * (ints(2, 1, kind) + ints(32, 2) + b"t" + bytes(data))


def write_model(model: str, directory: str, content: bytes) -> str:
    path = Path(directory) / f"ggml-{model}.bin"
    path.write_bytes(content)
    return str(path)


@pytest.fixture
def whisper(monkeypatch: pytest.MonkeyPatch) -> WhisperLog:
    log = WhisperLog()

    class Model:
        def __init__(self, model: str, **kwargs: Any) -> None:
            log.init.append((model, kwargs))

        def transcribe(self, audio: np.ndarray) -> list[Segment]:
            log.audio.append(audio)
            return log.segments

    def download_model(model: str, directory: str) -> str | None:
        log.downloads.append((model, directory))
        return log.download(model, directory)

    fake_module(monkeypatch, "pywhispercpp")
    fake_module(monkeypatch, "pywhispercpp.model", Model=Model)
    fake_module(monkeypatch, "pywhispercpp.utils", download_model=download_model)
    return log


def test_transcriber_loads_model_into_created_directory(
    whisper: WhisperLog, tmp_path: Path
) -> None:
    models_dir = tmp_path / "data" / "whisper"
    WhisperTranscriber("base.en", models_dir)

    assert models_dir.is_dir()
    assert [model for model, _ in whisper.downloads] == ["base.en"]
    assert list(models_dir.iterdir()) == [models_dir / "ggml-base.en.bin"]
    assert whisper.init == [
        (
            str(models_dir / "ggml-base.en.bin"),
            {
                "redirect_whispercpp_logs_to": None,
                "print_progress": False,
                "print_realtime": False,
            },
        )
    ]


def test_transcriber_does_not_download_an_existing_model(
    whisper: WhisperLog, tmp_path: Path
) -> None:
    (tmp_path / "ggml-base.en.bin").write_bytes(whisper_file())

    WhisperTranscriber("base.en", tmp_path)

    assert whisper.downloads == []
    assert len(whisper.init) == 1


def interrupt_download(model: str, directory: str) -> str:
    write_model(model, directory, b"lm")
    raise KeyboardInterrupt


@pytest.mark.parametrize(
    ("download", "error"),
    [
        (lambda model, directory: None, ValueError),
        (lambda model, directory: write_model(model, directory, b"<html>"), OSError),
        (lambda model, directory: write_model(model, directory, whisper_file()[:-1]), OSError),
        (interrupt_download, KeyboardInterrupt),
    ],
    ids=["unknown model", "not a model", "incomplete", "interrupted"],
)
def test_failed_download_leaves_nothing_behind(
    whisper: WhisperLog,
    tmp_path: Path,
    download: Callable[[str, str], str | None],
    error: type[BaseException],
) -> None:
    models_dir = tmp_path / "whisper"
    whisper.download = download

    with pytest.raises(error):
        WhisperTranscriber("base.en", models_dir)

    assert list(models_dir.iterdir()) == []
    assert whisper.init == []


def test_transcriber_refuses_an_existing_file_that_is_not_a_model(
    whisper: WhisperLog, tmp_path: Path
) -> None:
    path = tmp_path / "ggml-base.en.bin"
    path.write_bytes(b"<html>")

    with pytest.raises(OSError, match=re.escape(str(path))):
        WhisperTranscriber("base.en", tmp_path)

    assert whisper.downloads == []
    assert whisper.init == []


@pytest.mark.parametrize("kind", [0, 1, 7])
def test_whole_whisper_model(tmp_path: Path, kind: int) -> None:
    path = tmp_path / "model.bin"
    path.write_bytes(whisper_file(kind))
    assert is_whisper_model(path)


@pytest.mark.parametrize(
    "content",
    [
        b"",
        b"lmgg",
        b"<html>",
        whisper_file()[:100],
        whisper_file()[:-1],
        whisper_file(tensors=10),
        whisper_file() + b"x",
    ],
)
def test_damaged_whisper_model(tmp_path: Path, content: bytes) -> None:
    path = tmp_path / "model.bin"
    path.write_bytes(content)
    assert not is_whisper_model(path)


def test_transcribe_empty_input_skips_model(whisper: WhisperLog, tmp_path: Path) -> None:
    transcriber = WhisperTranscriber("base.en", tmp_path)

    assert transcriber.transcribe(np.zeros(0, dtype=np.int16)) == ""
    assert whisper.audio == []


def test_transcribe_scales_and_pads_short_audio(whisper: WhisperLog, tmp_path: Path) -> None:
    transcriber = WhisperTranscriber("base.en", tmp_path)

    transcriber.transcribe(np.array([16384, -32768, 32767], dtype=np.int16))

    audio = whisper.audio[0]
    assert audio.dtype == np.float32
    assert audio.size == 20_000
    assert audio[:3].tolist() == [0.5, -1.0, 32767 / 32768]
    assert not audio[3:].any()


def test_transcribe_does_not_pad_long_audio(whisper: WhisperLog, tmp_path: Path) -> None:
    transcriber = WhisperTranscriber("base.en", tmp_path)

    transcriber.transcribe(np.ones(32_000, dtype=np.int16))

    assert whisper.audio[0].size == 32_000


def test_transcribe_joins_and_cleans_segments(whisper: WhisperLog, tmp_path: Path) -> None:
    whisper.segments = [Segment(" What time "), Segment("[BLANK_AUDIO]"), Segment("is it? (music)")]
    transcriber = WhisperTranscriber("base.en", tmp_path)

    assert transcriber.transcribe(np.ones(100, dtype=np.int16)) == "What time is it?"


@pytest.mark.parametrize(
    ("raw", "clean"),
    [
        ("[BLANK_AUDIO]", ""),
        ("(wind blowing)", ""),
        ("  Hello [noise]  there (coughs) \n friend ", "Hello there friend"),
        ("Plain text.", "Plain text."),
    ],
)
def test_clean_transcript(raw: str, clean: str) -> None:
    assert clean_transcript(raw) == clean


@dataclass
class Chunk:
    audio_int16_array: Pcm
    sample_rate: int = 1000


@dataclass
class PiperLog:
    chunks: list[Chunk] = field(default_factory=list)
    downloads: list[tuple[str, Path]] = field(default_factory=list)
    loaded: list[Path] = field(default_factory=list)
    texts: list[str] = field(default_factory=list)


@pytest.fixture
def piper(monkeypatch: pytest.MonkeyPatch) -> PiperLog:
    log = PiperLog()

    class PiperVoice:
        @staticmethod
        def load(path: Path) -> "PiperVoice":
            log.loaded.append(path)
            return PiperVoice()

        def synthesize(self, text: str) -> list[Chunk]:
            log.texts.append(text)
            return log.chunks

    def download_voice(voice: str, directory: Path) -> None:
        log.downloads.append((voice, directory))

    fake_module(monkeypatch, "piper_tts", PiperVoice=PiperVoice)
    fake_module(monkeypatch, "piper_tts.download_voices", download_voice=download_voice)
    return log


@pytest.mark.parametrize(
    ("present", "downloads"),
    [
        ((), True),
        (("v.onnx",), True),
        (("v.onnx.json",), True),
        (("v.onnx", "v.onnx.json"), False),
    ],
)
def test_synthesizer_downloads_only_when_a_file_is_missing(
    piper: PiperLog, tmp_path: Path, present: tuple[str, ...], downloads: bool
) -> None:
    for name in present:
        (tmp_path / name).touch()

    PiperSynthesizer("v", tmp_path)

    assert piper.downloads == ([("v", tmp_path)] if downloads else [])
    assert piper.loaded == [tmp_path / "v.onnx"]


def test_damaged_voice(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    class PiperVoice:
        @staticmethod
        def load(path: Path) -> None:
            raise RuntimeError("INVALID_PROTOBUF")

    fake_module(monkeypatch, "piper_tts", PiperVoice=PiperVoice)
    for name in ("v.onnx", "v.onnx.json"):
        (tmp_path / name).touch()

    with pytest.raises(OSError, match=re.escape(str(tmp_path / "v.onnx"))):
        PiperSynthesizer("v", tmp_path)


def test_synthesizer_creates_voices_directory(piper: PiperLog, tmp_path: Path) -> None:
    voices_dir = tmp_path / "data" / "voices"

    PiperSynthesizer("v", voices_dir)

    assert voices_dir.is_dir()


def test_synthesize_puts_silence_between_chunks(piper: PiperLog, tmp_path: Path) -> None:
    piper.chunks = [Chunk(np.full(3, value, dtype=np.int16)) for value in (1, 2, 3)]

    clip = PiperSynthesizer("v", tmp_path).synthesize("One. Two. Three.")

    silence = [0] * 150
    assert piper.texts == ["One. Two. Three."]
    assert clip.sample_rate == 1000
    assert clip.samples.dtype == np.int16
    assert clip.samples.tolist() == [1] * 3 + silence + [2] * 3 + silence + [3] * 3


def test_synthesize_without_chunks_returns_empty_clip(piper: PiperLog, tmp_path: Path) -> None:
    clip = PiperSynthesizer("v", tmp_path).synthesize("")

    assert clip.samples.size == 0
    assert clip.samples.dtype == np.int16
    assert clip.sample_rate == 22_050


@pytest.fixture
def played(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Pcm, int, bool]]:
    calls: list[tuple[Pcm, int, bool]] = []

    def play(samples: Pcm, sample_rate: int, blocking: bool = False) -> None:
        calls.append((samples, sample_rate, blocking))

    fake_module(monkeypatch, "sounddevice", play=play)
    return calls


def test_player_plays_clip_and_blocks(played: list[tuple[Pcm, int, bool]]) -> None:
    clip = AudioClip(np.ones(4, dtype=np.int16), 16_000)

    SpeakerPlayer().play(clip)

    assert len(played) == 1
    assert played[0][0] is clip.samples
    assert played[0][1:] == (16_000, True)


def test_player_ignores_empty_clip(played: list[tuple[Pcm, int, bool]]) -> None:
    SpeakerPlayer().play(AudioClip(np.zeros(0, dtype=np.int16), 16_000))

    assert played == []


def test_tone_length_peak_and_fades() -> None:
    clip = tone([880, 660], seconds=0.1)

    assert clip.sample_rate == 22_050
    assert clip.samples.dtype == np.int16
    assert clip.samples.size == 2 * 2205
    peak = int(np.abs(clip.samples).max())
    assert 0.19 * 32767 < peak <= 0.2 * 32767
    for part in np.split(clip.samples, 2):
        assert part[0] == 0
        assert part[-1] == 0
        assert np.abs(part[:20]).max() < peak / 4
        assert np.abs(part[-20:]).max() < peak / 4


def test_tone_default_duration() -> None:
    assert tone([880]).samples.size == round(0.12 * 22_050)


def test_tone_without_frequencies_is_empty() -> None:
    assert tone([]).samples.size == 0
