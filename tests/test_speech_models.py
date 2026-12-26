"""The speech modules with their real models, on synthesized speech."""

import os
import re
import subprocess
import sys
from collections import deque
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Literal

import numpy as np
import pytest

from openassistant.config import Config
from openassistant.contracts import FRAME_SAMPLES, SAMPLE_RATE, Pcm, Plugin, Synthesizer
from openassistant.intents import IntentRouter
from openassistant.plugins import clock, timers
from openassistant.registry import ToolRegistry
from openassistant.speech.kokoro import KokoroSynthesizer, kokoro_files
from openassistant.speech.piper import PiperSynthesizer
from openassistant.speech.recorder import UtteranceRecorder
from openassistant.speech.spoken_text import SpokenText
from openassistant.speech.stt import WhisperTranscriber, whisper_model_path
from openassistant.speech.vad import SileroVad
from openassistant.speech.wake import MicroWakeWordDetector

pytestmark = pytest.mark.models

_ATTEMPTS = 3
_PREROLL_FRAMES = 10


class MemorySource:
    """A `FrameSource` that serves audio held in memory, then nothing."""

    def __init__(self, samples: Pcm) -> None:
        padding = -len(samples) % FRAME_SAMPLES
        padded = np.pad(samples, (0, padding))
        self._frames = deque(padded.reshape(-1, FRAME_SAMPLES))

    def read(self, timeout: float) -> Pcm | None:
        return self._frames.popleft() if self._frames else None

    def clear(self) -> None:
        self._frames.clear()


class FakeTimer:
    """Stands in for `threading.Timer`, so that no countdown really runs."""

    def __init__(self, interval: float, function: Callable[[], None]) -> None:
        self.interval = interval
        self.daemon = False

    def start(self) -> None:
        pass

    def cancel(self) -> None:
        pass


@pytest.fixture(scope="session")
def synthesizer() -> PiperSynthesizer:
    config = Config()
    return PiperSynthesizer(config.speech.piper_voice, config.data_dir / "voices")


@pytest.fixture(scope="session")
def wake() -> MicroWakeWordDetector:
    return MicroWakeWordDetector("hey_jarvis", 0.8)


@pytest.fixture(scope="session")
def vad() -> SileroVad:
    return SileroVad()


@pytest.fixture(scope="session")
def recorder(vad: SileroVad) -> UtteranceRecorder:
    return UtteranceRecorder(vad)


@pytest.fixture(scope="session")
def transcriber() -> WhisperTranscriber:
    return WhisperTranscriber("base.en", Config().data_dir / "whisper")


def spoken(synthesizer: Synthesizer, sentence: str) -> Pcm:
    """The sentence as the microphone would record it, with silence before and after it."""
    clips = list(synthesizer.synthesize(sentence))
    samples = np.concatenate([clip.samples for clip in clips])
    sample_rate = clips[0].sample_rate
    length = round(len(samples) * SAMPLE_RATE / sample_rate)
    times = np.arange(length) / SAMPLE_RATE
    resampled = np.interp(times, np.arange(len(samples)) / sample_rate, samples).astype(np.int16)
    before = np.zeros(SAMPLE_RATE, dtype=np.int16)
    after = np.zeros(2 * SAMPLE_RATE, dtype=np.int16)
    return np.concatenate([before, resampled, after])


def speak(synthesizer: Synthesizer, sentence: str) -> MemorySource:
    return MemorySource(spoken(synthesizer, sentence))


def wait_for_wake_word(wake: MicroWakeWordDetector, source: MemorySource) -> list[Pcm] | None:
    """Read until the wake word and return the pre-roll, or None if it is never heard."""
    wake.reset()
    preroll: deque[Pcm] = deque(maxlen=_PREROLL_FRAMES)
    while (frame := source.read(timeout=0.1)) is not None:
        preroll.append(frame)
        if wake.detect(frame):
            return list(preroll)
    return None


def assert_command(
    sentence: str,
    plugin: Plugin,
    expected_reply: str,
    synthesizer: PiperSynthesizer,
    wake: MicroWakeWordDetector,
    recorder: UtteranceRecorder,
    transcriber: WhisperTranscriber,
) -> None:
    """Say the sentence up to 3 times until the wake word and the command both work."""
    registry = ToolRegistry()
    registry.add_plugin(plugin)
    router = IntentRouter(registry)
    failures: list[str] = []
    for _ in range(_ATTEMPTS):
        source = speak(synthesizer, sentence)
        preroll = wait_for_wake_word(wake, source)
        if preroll is None:
            failures.append("wake word not detected")
            continue
        command = recorder.record(source, preroll)
        if command is None:
            failures.append("no speech recorded")
            continue
        text = transcriber.transcribe(command)
        reply = router.respond(text)
        if reply == expected_reply:
            return
        failures.append(f"heard {text!r}, replied {reply!r}")
    pytest.fail(f"{sentence!r} failed {_ATTEMPTS} times: {failures}")


def test_spoken_command_sets_a_timer(
    synthesizer: PiperSynthesizer,
    wake: MicroWakeWordDetector,
    recorder: UtteranceRecorder,
    transcriber: WhisperTranscriber,
) -> None:
    started: list[FakeTimer] = []

    def make_timer(interval: float, function: Callable[[], None]) -> FakeTimer:
        started.append(FakeTimer(interval, function))
        return started[-1]

    service = timers.TimerService(lambda text: None, timer_factory=make_timer)

    assert_command(
        "Hey Jarvis, set a timer for ten minutes.",
        timers.build_plugin(service),
        "Timer set for 10 minutes.",
        synthesizer,
        wake,
        recorder,
        transcriber,
    )

    assert [timer.interval for timer in started] == [600]


def test_spoken_command_tells_the_time(
    synthesizer: PiperSynthesizer,
    wake: MicroWakeWordDetector,
    recorder: UtteranceRecorder,
    transcriber: WhisperTranscriber,
) -> None:
    assert_command(
        "Hey Jarvis, what time is it?",
        clock.build_plugin(lambda zone: datetime(2026, 12, 25, 15, 5)),
        "It's 3:05 PM.",
        synthesizer,
        wake,
        recorder,
        transcriber,
    )


def test_other_speech_does_not_wake(
    synthesizer: PiperSynthesizer, wake: MicroWakeWordDetector
) -> None:
    source = speak(synthesizer, "What a lovely day it is for a walk in the park.")

    assert wait_for_wake_word(wake, source) is None


@pytest.mark.parametrize("voice", ["af_heart", "bf_emma"])
@pytest.mark.parametrize("model", ["full", "small"])
def test_kokoro_is_understood(
    transcriber: WhisperTranscriber, model: Literal["full", "small"], voice: str
) -> None:
    kokoro = KokoroSynthesizer(model, voice, Config().data_dir / "kokoro")
    synthesizer = SpokenText(kokoro, {})

    for sentence in (
        "Barack Obama was the 44th president of the United States.",
        "Sorry, I don't have an answer for that.",
    ):
        heard = transcriber.transcribe(spoken(synthesizer, sentence))
        assert re.findall(r"[\w']+", heard.lower()) == re.findall(r"[\w']+", sentence.lower())


def test_silence_is_transcribed_as_nothing(transcriber: WhisperTranscriber) -> None:
    assert transcriber.transcribe(np.zeros(2 * SAMPLE_RATE, dtype=np.int16)) == ""


def run_and_fail(
    tmp_path: Path,
    *,
    stt_model: str = "base.en",
    tts_engine: str = "piper",
    setup: str = "",
    proxy: str | None = None,
) -> "subprocess.CompletedProcess[str]":
    """Run `openassistant run` where loading fails, after the Python statements in `setup`.

    This needs its own process, because the wake word library can crash Python here. The
    microphone is never opened, because loading fails first.
    """
    config = tmp_path / "config.toml"
    config.write_text(
        f"data_dir = '{tmp_path}'\n[light]\nenabled = false\n"
        f"[speech]\nstt_model = '{stt_model}'\ntts_engine = '{tts_engine}'\n",
        encoding="utf-8",
    )
    program = (
        f"import sys\n{setup}\nfrom openassistant.cli import main\nsys.exit(main(sys.argv[1:]))"
    )
    environment = dict(os.environ)
    if proxy is not None:
        environment |= {name: proxy for name in ("HTTPS_PROXY", "https_proxy")}
        environment |= {name: "" for name in ("NO_PROXY", "no_proxy")}
    return subprocess.run(
        [sys.executable, "-c", program, "--config", str(config), "run"],
        capture_output=True,
        text=True,
        timeout=60,
        env=environment,
    )


def copy_whisper_model(tmp_path: Path) -> None:
    target = whisper_model_path("base.en", tmp_path / "whisper")
    target.parent.mkdir()
    target.symlink_to(whisper_model_path("base.en", Config().data_dir / "whisper"))


@pytest.mark.usefixtures("transcriber")
@pytest.mark.parametrize("part", [0, 0.5])
def test_run_reports_a_damaged_model(tmp_path: Path, part: float) -> None:
    model = whisper_model_path("base.en", tmp_path / "whisper")
    model.parent.mkdir()
    whole = whisper_model_path("base.en", Config().data_dir / "whisper").read_bytes()
    model.write_bytes(whole[: int(len(whole) * part)] or b"x")

    result = run_and_fail(tmp_path)

    assert result.returncode == 1
    assert result.stderr == (
        f"Could not load the speech models: {model} is not a complete Whisper model. "
        "Delete it and run: openassistant setup\n"
    )


def test_run_reports_an_unknown_model(tmp_path: Path) -> None:
    result = run_and_fail(tmp_path, stt_model="nope")
    assert result.returncode == 1
    assert "There is no Whisper model called nope\n" in result.stderr


def test_run_reports_a_failed_download(tmp_path: Path) -> None:
    result = run_and_fail(tmp_path, proxy="http://127.0.0.1:1")
    assert result.returncode == 1
    assert "Could not load the speech models: " in result.stderr


@pytest.mark.usefixtures("transcriber")
def test_run_reports_a_damaged_voice(tmp_path: Path) -> None:
    copy_whisper_model(tmp_path)
    voice = tmp_path / "voices" / "en_US-ljspeech-medium.onnx"
    voice.parent.mkdir()
    voice.write_bytes(b"x")
    voice.with_name(f"{voice.name}.json").write_text("{}", encoding="utf-8")

    result = run_and_fail(tmp_path)

    assert result.returncode == 1
    assert f"{voice} is not a working Piper voice" in result.stderr


@pytest.mark.usefixtures("transcriber")
def test_run_reports_a_damaged_kokoro_file(tmp_path: Path) -> None:
    copy_whisper_model(tmp_path)
    directory = tmp_path / "kokoro"
    directory.mkdir()
    for path in kokoro_files("full", "af_heart", directory):
        path.write_bytes(b"x")

    result = run_and_fail(tmp_path, tts_engine="kokoro")

    assert result.returncode == 1
    assert f"{directory} has a damaged Kokoro file" in result.stderr


@pytest.mark.usefixtures("transcriber")
@pytest.mark.parametrize(
    ("setup", "status"),
    [
        ("sys.modules['piper_tts'] = None", 2),
        (
            "import piper_tts\n"
            "def interrupt(*args): raise KeyboardInterrupt\n"
            "piper_tts.PiperVoice.load = interrupt",
            0,
        ),
    ],
    ids=["piper missing", "ctrl-c"],
)
def test_run_ends_cleanly_while_loading(tmp_path: Path, setup: str, status: int) -> None:
    copy_whisper_model(tmp_path)
    for name in ("en_US-ljspeech-medium.onnx", "en_US-ljspeech-medium.onnx.json"):
        path = tmp_path / "voices" / name
        path.parent.mkdir(exist_ok=True)
        path.touch()
    assert run_and_fail(tmp_path, setup=setup).returncode == status
