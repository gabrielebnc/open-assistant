import logging
import threading
from collections.abc import Iterator, Sequence

import numpy as np
import pytest

from openassistant.contracts import FRAME_SAMPLES, AudioClip, FrameSource, Pcm
from openassistant.speech.recorder import UtteranceRecorder
from openassistant.voice_loop import VoiceLoop

WAKE = 1  # value of a frame that the fake detector takes for the wake word
QUIET = 0


def make_frame(value: int) -> Pcm:
    return np.full(FRAME_SAMPLES, value, dtype=np.int16)


def clip(name: str) -> AudioClip:
    # The name travels in the samples, so the player can record what it played.
    return AudioClip(np.frombuffer(name.encode("utf-16-le"), dtype=np.int16), 16_000)


def clip_name(audio: AudioClip) -> str:
    return audio.samples.tobytes().decode("utf-16-le")


class Fakes:
    """Every collaborator of the loop, writing what happens to one shared log."""

    def __init__(self) -> None:
        self.events: list[str] = []
        self.frames: list[Pcm] = []
        self.now = 0.0
        self.samples: Pcm | None = make_frame(7)
        self.transcript = "what time is it"
        self.reply = "It is noon."
        self.respond_error: Exception | None = None
        self.record_error: Exception | None = None
        self.broken_text: set[str] = set()
        self.prerolls: list[list[int]] = []
        self.timeouts: list[float] = []
        self.stop: threading.Event | None = None

    # FrameSource
    def read(self, timeout: float) -> Pcm | None:
        self.timeouts.append(timeout)
        if self.frames:
            return self.frames.pop(0)
        if self.stop is not None:
            self.stop.set()
        return None

    def clear(self) -> None:
        self.events.append("clear")
        self.frames.clear()

    # WakeWordDetector
    def detect(self, frame: Pcm) -> bool:
        return int(frame[0]) == WAKE

    def reset(self) -> None:
        self.events.append("reset")

    # Transcriber
    def transcribe(self, samples: Pcm) -> str:
        self.events.append("transcribe")
        return self.transcript

    # Synthesizer
    def synthesize(self, text: str) -> Iterator[AudioClip]:
        if text in self.broken_text:
            raise RuntimeError("synthesis failed")
        yield clip(text)

    # AudioPlayer
    def play(self, audio: AudioClip) -> None:
        self.events.append(f"play {clip_name(audio)}")

    def respond(self, text: str) -> str:
        self.events.append(f"respond {text}")
        if self.respond_error is not None:
            raise self.respond_error
        return self.reply

    def status(self, status: str) -> None:
        self.events.append(f"status {status}")

    def listening(self, is_listening: bool) -> None:
        self.events.append("lit" if is_listening else "dark")

    def clock(self) -> float:
        return self.now


class FakeRecorder(UtteranceRecorder):
    def __init__(self, fakes: Fakes) -> None:
        self._fakes = fakes

    def record(self, source: FrameSource, preroll: Sequence[Pcm]) -> Pcm | None:
        self._fakes.events.append("record")
        self._fakes.prerolls.append([int(frame[0]) for frame in preroll])
        if self._fakes.record_error is not None:
            raise self._fakes.record_error
        return self._fakes.samples


def make_loop(fakes: Fakes) -> VoiceLoop:
    return VoiceLoop(
        source=fakes,
        wake=fakes,
        recorder=FakeRecorder(fakes),
        transcriber=fakes,
        synthesizer=fakes,
        player=fakes,
        respond=fakes.respond,
        heard_chime=clip("heard"),
        alert_chime=clip("alert"),
        on_status=fakes.status,
        on_listening=fakes.listening,
        clock=fakes.clock,
    )


def wake_up(fakes: Fakes, loop: VoiceLoop) -> None:
    fakes.frames.append(make_frame(WAKE))
    loop.step()


CLEANUP = ["clear", "reset"]


def announcement(text: str) -> list[str]:
    return ["play alert", f"play {text}", *CLEANUP]


@pytest.fixture
def fakes() -> Fakes:
    return Fakes()


def test_full_conversation_in_order(fakes: Fakes) -> None:
    wake_up(fakes, make_loop(fakes))

    assert fakes.events == [
        "status Listening",
        "lit",
        "record",
        "dark",
        "play heard",
        "transcribe",
        "status You: what time is it",
        "respond what time is it",
        "status Assistant: It is noon.",
        "play It is noon.",
        *CLEANUP,
    ]


def test_nothing_happens_without_a_frame_or_the_wake_word(fakes: Fakes) -> None:
    loop = make_loop(fakes)

    loop.step()
    fakes.frames.append(make_frame(QUIET))
    loop.step()

    assert fakes.events == []
    assert fakes.timeouts == [0.1, 0.1]


def test_recorder_gets_the_last_ten_frames_including_the_wake_word(fakes: Fakes) -> None:
    loop = make_loop(fakes)
    fakes.frames = [make_frame(value) for value in range(100, 112)]
    for _ in range(12):
        loop.step()

    wake_up(fakes, loop)

    assert fakes.prerolls == [[*range(103, 112), WAKE]]


def test_preroll_is_emptied_after_a_conversation(fakes: Fakes) -> None:
    loop = make_loop(fakes)

    wake_up(fakes, loop)
    wake_up(fakes, loop)

    assert fakes.prerolls == [[WAKE], [WAKE]]


def test_no_speech(fakes: Fakes) -> None:
    fakes.samples = None

    wake_up(fakes, make_loop(fakes))

    assert fakes.events == ["status Listening", "lit", "record", "dark", *CLEANUP]


def test_empty_transcript(fakes: Fakes) -> None:
    fakes.transcript = ""

    wake_up(fakes, make_loop(fakes))

    assert fakes.events == [
        "status Listening",
        "lit",
        "record",
        "dark",
        "play heard",
        "transcribe",
        *CLEANUP,
    ]


def test_empty_reply(fakes: Fakes) -> None:
    fakes.reply = ""

    wake_up(fakes, make_loop(fakes))

    assert fakes.events[-4:] == [
        "status You: what time is it",
        "respond what time is it",
        *CLEANUP,
    ]


def test_say_does_nothing_for_empty_text(fakes: Fakes) -> None:
    make_loop(fakes).say("")

    assert fakes.events == []


def test_the_next_part_is_prepared_while_one_is_played() -> None:
    prepared = threading.Event()
    played: list[str] = []

    class Parts(Fakes):
        def synthesize(self, text: str) -> Iterator[AudioClip]:
            yield clip("One.")
            prepared.set()
            yield clip("Two.")
            raise RuntimeError("synthesis failed")

        def play(self, audio: AudioClip) -> None:
            assert prepared.wait(timeout=5)
            played.append(clip_name(audio))

    with pytest.raises(RuntimeError, match="synthesis failed"):
        make_loop(Parts()).say("One. Two. Three.")

    assert played == ["One.", "Two."]


def test_announcement_is_played_three_times_five_seconds_apart(fakes: Fakes) -> None:
    loop = make_loop(fakes)
    loop.announce("Timer done.")
    played_at = []

    for tick in range(200):
        fakes.now = tick * 0.5
        before = len(fakes.events)
        loop.step()
        if len(fakes.events) > before:
            assert fakes.events[before:] == announcement("Timer done.")
            played_at.append(fakes.now)

    assert played_at == [0.0, 5.0, 10.0]


def test_announcing_reads_no_frame_and_discards_the_preroll(fakes: Fakes) -> None:
    loop = make_loop(fakes)
    fakes.frames = [make_frame(100)]
    loop.step()
    loop.announce("Timer done.")
    fakes.timeouts.clear()

    loop.step()
    assert fakes.timeouts == []
    wake_up(fakes, loop)

    assert fakes.prerolls == [[WAKE]]


def test_announce_from_another_thread_only_queues(fakes: Fakes) -> None:
    loop = make_loop(fakes)
    thread = threading.Thread(target=loop.announce, args=("Timer done.",))
    thread.start()
    thread.join()

    assert fakes.events == []
    loop.step()
    assert fakes.events == announcement("Timer done.")


def test_wake_word_silences_repeats_but_not_unplayed_announcements(fakes: Fakes) -> None:
    loop = make_loop(fakes)
    loop.announce("first")
    loop.step()
    fakes.samples = None

    # Queued during the same step as the wake word, so it has not been played yet.
    def read_and_announce(timeout: float) -> Pcm:
        loop.announce("second")
        return make_frame(WAKE)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(fakes, "read", read_and_announce)
        loop.step()

    fakes.events.clear()
    for tick in range(100):
        fakes.now = 1.0 + tick
        loop.step()

    assert fakes.events == announcement("second") * 3


def test_exception_in_respond_does_not_end_the_loop(
    fakes: Fakes, caplog: pytest.LogCaptureFixture
) -> None:
    loop = make_loop(fakes)
    fakes.respond_error = RuntimeError("boom")

    with caplog.at_level(logging.ERROR):
        wake_up(fakes, loop)

    assert fakes.events[-3:] == ["play Sorry, something went wrong.", *CLEANUP]
    assert "boom" in caplog.text

    fakes.respond_error = None
    wake_up(fakes, loop)
    assert fakes.events[-3:] == ["play It is noon.", *CLEANUP]


def test_listening_ends_when_recording_fails(fakes: Fakes) -> None:
    fakes.record_error = RuntimeError("no microphone")

    wake_up(fakes, make_loop(fakes))

    assert fakes.events == [
        "status Listening",
        "lit",
        "record",
        "dark",
        "play Sorry, something went wrong.",
        *CLEANUP,
    ]


def test_failure_to_say_sorry_is_logged(fakes: Fakes, caplog: pytest.LogCaptureFixture) -> None:
    fakes.respond_error = RuntimeError("boom")
    fakes.broken_text = {"Sorry, something went wrong."}

    with caplog.at_level(logging.ERROR):
        wake_up(fakes, make_loop(fakes))

    assert fakes.events[-2:] == CLEANUP
    assert "synthesis failed" in caplog.text


def test_failed_announcement_is_logged_and_dropped(
    fakes: Fakes, caplog: pytest.LogCaptureFixture
) -> None:
    loop = make_loop(fakes)
    fakes.broken_text = {"Timer done."}
    loop.announce("Timer done.")

    with caplog.at_level(logging.ERROR):
        loop.step()
    fakes.now = 100.0
    loop.step()

    assert fakes.events == ["play alert", *CLEANUP]
    assert "synthesis failed" in caplog.text


def test_run_reports_ready_and_ends_when_stop_is_set(fakes: Fakes) -> None:
    fakes.stop = threading.Event()
    fakes.frames = [make_frame(QUIET), make_frame(QUIET)]

    make_loop(fakes).run(fakes.stop)

    assert fakes.events == ["status Ready"]
    assert len(fakes.timeouts) == 3
