import sys
from collections.abc import Iterator, Sequence
from enum import StrEnum
from types import ModuleType
from typing import Any

import numpy as np
import pytest

from openassistant.contracts import FRAME_SAMPLES, SAMPLE_RATE, Pcm
from openassistant.speech.microphone import MicrophoneSource
from openassistant.speech.recorder import UtteranceRecorder
from openassistant.speech.vad import SileroVad
from openassistant.speech.wake import MicroWakeWordDetector

SPEECH = 1000
SILENCE = 0


def frame(value: int) -> Pcm:
    return np.full(FRAME_SAMPLES, value, dtype=np.int16)


def speech(count: int) -> list[Pcm | None]:
    return [frame(SPEECH + i) for i in range(count)]


def silence(count: int) -> list[Pcm | None]:
    return [frame(SILENCE) for _ in range(count)]


class FakeSource:
    """Serves the given items, then None for ever."""

    def __init__(self, items: Sequence[Pcm | None] = ()) -> None:
        self.items = list(items)
        self.reads = 0
        self.timeouts: set[float] = set()

    def read(self, timeout: float) -> Pcm | None:
        self.timeouts.add(timeout)
        self.reads += 1
        assert self.reads < 10_000, "the recorder does not stop"
        return self.items.pop(0) if self.items else None

    def clear(self) -> None:
        self.items.clear()


class FakeVad:
    def __init__(self) -> None:
        self.seen: list[Pcm] = []
        self.resets = 0

    def speech_probability(self, frame: Pcm) -> float:
        self.seen.append(frame)
        return 0.9 if frame[0] >= SPEECH else 0.1

    def reset(self) -> None:
        self.resets += 1


def joined(items: Sequence[Pcm | None]) -> Pcm:
    return np.concatenate([item for item in items if item is not None])


# 0.8 s of silence is 25 frames of 32 ms.
END = 25


def test_normal_utterance_keeps_preroll_and_all_frames() -> None:
    vad = FakeVad()
    preroll = [frame(1), frame(2)]
    items = silence(5) + speech(20) + silence(END)
    source = FakeSource(items + speech(3))

    result = UtteranceRecorder(vad).record(source, preroll)

    assert result is not None
    assert result.dtype == np.int16
    np.testing.assert_array_equal(result, joined([*preroll, *items]))
    assert source.reads == len(items)
    assert source.timeouts == {1.0}
    assert vad.resets == 1
    assert len(vad.seen) == len(items)


def test_no_speech_returns_none_after_start_timeout() -> None:
    source = FakeSource(silence(200))

    assert UtteranceRecorder(FakeVad()).record(source, [frame(SPEECH)] * 10) is None
    assert source.reads == 4 * SAMPLE_RATE // FRAME_SAMPLES


def test_blip_is_forgotten_and_the_command_is_recorded_whole() -> None:
    items = speech(3) + silence(40) + speech(20) + silence(END)
    source = FakeSource(items)

    result = UtteranceRecorder(FakeVad()).record(source, [])

    assert result is not None
    np.testing.assert_array_equal(result, joined(items))


def test_ten_silent_frames_reset_the_speech_count() -> None:
    source = FakeSource(speech(7) + silence(10) + speech(7))

    assert UtteranceRecorder(FakeVad()).record(source, []) is None


def test_nine_silent_frames_keep_the_speech_count() -> None:
    items = speech(7) + silence(9) + speech(1) + silence(END)

    result = UtteranceRecorder(FakeVad()).record(FakeSource(items), [])

    assert result is not None
    np.testing.assert_array_equal(result, joined(items))


def test_short_pause_does_not_stop_recording() -> None:
    items = speech(10) + silence(END - 1) + speech(10) + silence(END)

    result = UtteranceRecorder(FakeVad()).record(FakeSource(items), [])

    assert result is not None
    np.testing.assert_array_equal(result, joined(items))


def test_max_seconds_stops_continuous_speech() -> None:
    source = FakeSource(speech(100))

    result = UtteranceRecorder(FakeVad(), max_seconds=1.0).record(source, [frame(1)] * 2)

    assert result is not None
    assert len(result) == 32 * FRAME_SAMPLES
    assert source.reads == 30


def test_source_that_only_returns_none_ends() -> None:
    source = FakeSource()

    assert UtteranceRecorder(FakeVad()).record(source, [frame(1)]) is None
    assert source.reads == 4


def test_none_after_speech_counts_as_silence_and_adds_no_audio() -> None:
    items = speech(10)
    source = FakeSource(items)

    result = UtteranceRecorder(FakeVad()).record(source, [])

    assert result is not None
    np.testing.assert_array_equal(result, joined(items))
    assert source.reads == 11


def feed(microphone: MicrophoneSource, block: Pcm) -> None:
    microphone._callback(block, FRAME_SAMPLES, None, None)


def test_callback_copies_the_first_channel() -> None:
    microphone = MicrophoneSource()
    block = frame(7).reshape(-1, 1)

    feed(microphone, block)
    block[:] = 0
    result = microphone.read(timeout=0)

    assert result is not None
    np.testing.assert_array_equal(result, frame(7))
    assert microphone.read(timeout=0) is None


def test_overflow_drops_the_oldest_frames() -> None:
    microphone = MicrophoneSource()
    for value in range(323):
        feed(microphone, frame(value).reshape(-1, 1))

    values = []
    while (result := microphone.read(timeout=0)) is not None:
        values.append(int(result[0]))

    assert values == list(range(3, 323))


def test_clear_empties_the_queue() -> None:
    microphone = MicrophoneSource()
    for value in range(3):
        feed(microphone, frame(value).reshape(-1, 1))

    microphone.clear()

    assert microphone.read(timeout=0) is None


class FakeStream:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.calls: list[str] = []

    def start(self) -> None:
        self.calls.append("start")

    def stop(self) -> None:
        self.calls.append("stop")

    def close(self) -> None:
        self.calls.append("close")


def test_context_opens_and_closes_the_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    streams: list[FakeStream] = []

    def open_stream(**kwargs: Any) -> FakeStream:
        streams.append(FakeStream(**kwargs))
        return streams[-1]

    module = ModuleType("sounddevice")
    monkeypatch.setattr(module, "InputStream", open_stream, raising=False)
    monkeypatch.setitem(sys.modules, "sounddevice", module)

    with MicrophoneSource() as microphone:
        assert streams[0].calls == ["start"]

    assert streams[0].calls == ["start", "stop", "close"]
    assert streams[0].kwargs == {
        "samplerate": SAMPLE_RATE,
        "channels": 1,
        "dtype": "int16",
        "blocksize": FRAME_SAMPLES,
        "callback": microphone._callback,
    }


class FakeModel(StrEnum):
    HEY_JARVIS = "hey_jarvis"


class FakeWakeWord:
    def __init__(self, model: FakeModel) -> None:
        self.model = model
        self.probability_cutoff = 0.97
        self.results: list[bool | None] = []
        self.processed: list[object] = []
        self.resets = 0

    @classmethod
    def from_builtin(cls, model: FakeModel) -> "FakeWakeWord":
        return cls(model)

    def process_streaming(self, features: object) -> bool | None:
        self.processed.append(features)
        return self.results.pop(0)

    def reset(self) -> None:
        self.resets += 1


class FakeFeatures:
    def __init__(self) -> None:
        self.audio: list[bytes] = []
        self.outputs: list[str] = []
        self.resets = 0

    def process_streaming(self, audio: bytes) -> Iterator[str]:
        self.audio.append(audio)
        yield from self.outputs

    def reset(self) -> None:
        self.resets += 1


def test_wake_word_detector(monkeypatch: pytest.MonkeyPatch) -> None:
    module = ModuleType("pymicro_wakeword")
    for name, value in (
        ("MicroWakeWord", FakeWakeWord),
        ("MicroWakeWordFeatures", FakeFeatures),
        ("Model", FakeModel),
    ):
        monkeypatch.setattr(module, name, value, raising=False)
    monkeypatch.setitem(sys.modules, "pymicro_wakeword", module)

    detector = MicroWakeWordDetector("hey_jarvis", 0.8)
    wake_word: Any = detector._wake_word
    features: Any = detector._features
    assert wake_word.model is FakeModel.HEY_JARVIS
    assert wake_word.probability_cutoff == 0.8

    features.outputs = ["a", "b", "c"]
    wake_word.results = [None, True, False]
    assert detector.detect(frame(5)) is True
    assert features.audio == [frame(5).tobytes()]
    assert wake_word.processed == ["a", "b", "c"]

    wake_word.results = [None, False, False]
    assert detector.detect(frame(5)) is False

    features.outputs = []
    assert detector.detect(frame(5)) is False

    detector.reset()
    assert (wake_word.resets, features.resets) == (1, 1)


class FakeSilero:
    def __init__(self) -> None:
        self.audio: list[bytes] = []
        self.resets = 0

    def __call__(self, audio: bytes) -> float:
        self.audio.append(audio)
        return 0.75

    def reset(self) -> None:
        self.resets += 1


def test_silero_vad(monkeypatch: pytest.MonkeyPatch) -> None:
    module = ModuleType("pysilero_vad")
    monkeypatch.setattr(module, "SileroVoiceActivityDetector", FakeSilero, raising=False)
    monkeypatch.setitem(sys.modules, "pysilero_vad", module)

    vad = SileroVad()
    detector: Any = vad._detector

    assert vad.speech_probability(frame(3)) == 0.75
    assert detector.audio == [frame(3).tobytes()]
    vad.reset()
    assert detector.resets == 1
