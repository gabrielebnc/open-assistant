import io
import logging
import socket
import subprocess
import sys
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType, TracebackType
from typing import Any, Self

import httpx
import numpy as np
import pytest

from openassistant import cli
from openassistant.config import Config
from openassistant.contracts import FRAME_SAMPLES, AudioClip, Panel, Pcm
from openassistant.display.server import DisplayServer
from openassistant.speech.player import tone

VOICE_LIBRARIES = ("sounddevice", "pywhispercpp", "piper_tts", "pymicro_wakeword", "pysilero_vad")


def write_config(tmp_path: Path, top: str = "", light: bool = False) -> str:
    path = tmp_path / "config.toml"
    data_dir = (tmp_path / "data").as_posix()
    path.write_text(
        f'data_dir = "{data_dir}"\n{top}\n[llm]\nbase_url = "http://127.0.0.1:1/v1"\n'
        f"[light]\nenabled = {str(light).lower()}\n"
    )
    return str(path)


class Terminal(io.StringIO):
    def isatty(self) -> bool:
        return True


def test_text_answers_each_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    lines = "what time is it\n\n   \nstop\nset a timer for 10 minutes\nhow long is left\n"
    monkeypatch.setattr("sys.stdin", io.StringIO(lines + "tell me a joke"))

    assert cli.main(["--config", write_config(tmp_path), "text"]) == 0

    output = capsys.readouterr().out.splitlines()
    assert len(output) == 4
    assert output[0].startswith("It's ")
    assert output[1] == "Timer set for 10 minutes."
    assert output[2].startswith("Your timer has ")
    assert output[3] == "I can't reach my language model right now."


def test_text_prompts_on_a_terminal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("sys.stdin", Terminal("stop\n"))

    assert cli.main(["--config", write_config(tmp_path), "text"]) == 0

    assert capsys.readouterr().out == "> > "


class FakeAssistant:
    def __init__(self, handle: Callable[[str], str]) -> None:
        self.handle = handle


class FakeApp:
    def __init__(self, handle: Callable[[str], str]) -> None:
        self.assistant = FakeAssistant(handle)
        self.closed = False

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.closed = True


def test_text_prints_announcements_and_slow_tool_notice_until_ctrl_c(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    apps: list[FakeApp] = []

    def fake_build_app(
        config: Config, *, announce: Callable[[str], None], on_slow_tool: Callable[[], None]
    ) -> FakeApp:
        def handle(text: str) -> str:
            if text == "quit":
                raise KeyboardInterrupt
            on_slow_tool()
            announce("Timer done: pasta.")
            return "Sunny."

        apps.append(FakeApp(handle))
        return apps[0]

    monkeypatch.setattr(cli, "build_app", fake_build_app)
    monkeypatch.setattr("sys.stdin", io.StringIO("weather\nquit\nweather\n"))

    assert cli.main(["--config", write_config(tmp_path), "text"]) == 0

    assert capsys.readouterr().out == "Let me look that up.\nTimer done: pasta.\nSunny.\n"
    assert apps[0].closed


@pytest.mark.parametrize(
    "content",
    ["unknown = 1\n", "[speech]\nwake_cutoff = 1.5\n", "not toml\n", None],
    ids=["unknown key", "bad value", "bad syntax", "missing file"],
)
def test_bad_configuration_file_exits_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], content: str | None
) -> None:
    path = tmp_path / "config.toml"
    if content is not None:
        path.write_text(content)

    assert cli.main(["--config", str(path), "text"]) == 2

    captured = capsys.readouterr()
    assert captured.err.startswith("Configuration error: ")
    assert len(captured.err.splitlines()) == 1
    assert captured.out == ""


@pytest.mark.parametrize("command", ["text", "run", "doctor"])
def test_unknown_plugin_exits_2(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    command: str,
) -> None:
    install_fake_speech(monkeypatch)

    config = write_config(tmp_path, 'enabled_plugins = ["nope"]')
    assert cli.main(["--config", config, command]) == 2

    error = capsys.readouterr().err
    assert error.startswith("Configuration error: Unknown plugins: nope.")
    assert len(error.splitlines()) == 1


class FakeSpeech:
    """Stands in for every speech class, and records how each was built and used."""

    def __init__(self) -> None:
        self.built: dict[str, tuple[Any, ...]] = {}
        self.played: list[AudioClip] = []
        self.spoken: list[str] = []
        self.frames: list[Pcm] = []
        self.microphone_open = False


class FakeSource:
    def __init__(self, speech: FakeSpeech) -> None:
        self._speech = speech

    def __enter__(self) -> Self:
        self._speech.microphone_open = True
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self._speech.microphone_open = False

    def read(self, timeout: float) -> Pcm | None:
        if not self._speech.frames:
            raise KeyboardInterrupt
        return self._speech.frames.pop(0)

    def clear(self) -> None:
        return None


class FakeWake:
    def detect(self, frame: Pcm) -> bool:
        return bool(frame[0] == 2)

    def reset(self) -> None:
        return None


class FakeVad:
    def speech_probability(self, frame: Pcm) -> float:
        return float(frame[0] == 1)

    def reset(self) -> None:
        return None


class FakeTranscriber:
    def transcribe(self, samples: Pcm) -> str:
        return "what time is it"


class FakeSynthesizer:
    def __init__(self, speech: FakeSpeech) -> None:
        self._speech = speech

    def synthesize(self, text: str) -> Iterator[AudioClip]:
        self._speech.spoken.append(text)
        yield AudioClip(np.zeros(1, dtype=np.int16), 22_050)


class FakePlayer:
    def __init__(self, speech: FakeSpeech) -> None:
        self._speech = speech

    def play(self, clip: AudioClip) -> None:
        self._speech.played.append(clip)


def frame(value: int) -> Pcm:
    return np.full(FRAME_SAMPLES, value, dtype=np.int16)


def install_fake_speech(monkeypatch: pytest.MonkeyPatch) -> FakeSpeech:
    speech = FakeSpeech()

    def factory(name: str, instance: object) -> Callable[..., object]:
        def build(*args: object) -> object:
            speech.built[name] = args
            return instance

        return build

    for name, instance in (
        ("MicrophoneSource", FakeSource(speech)),
        ("MicroWakeWordDetector", FakeWake()),
        ("SileroVad", FakeVad()),
        ("WhisperTranscriber", FakeTranscriber()),
        ("KokoroSynthesizer", FakeSynthesizer(speech)),
        ("PiperSynthesizer", FakeSynthesizer(speech)),
        ("SpeakerPlayer", FakePlayer(speech)),
    ):
        monkeypatch.setattr(cli, name, factory(name, instance))
    return speech


def test_run_connects_the_speech_parts_to_the_assistant(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    speech = install_fake_speech(monkeypatch)
    # The wake word, a spoken command, then enough silence to end it.
    speech.frames = [frame(2), *[frame(1)] * 8, *[frame(0)] * 30]

    assert cli.main(["--config", write_config(tmp_path), "run"]) == 0

    data_dir = tmp_path / "data"
    assert speech.built["MicroWakeWordDetector"] == ("hey_jarvis", 0.8)
    assert speech.built["WhisperTranscriber"] == ("base.en", data_dir / "whisper")
    assert speech.built["KokoroSynthesizer"] == ("full", "af_heart", data_dir / "kokoro")
    assert "PiperSynthesizer" not in speech.built
    assert [reply[:5] for reply in speech.spoken] == ["It's "]
    np.testing.assert_array_equal(speech.played[0].samples, tone([880]).samples)
    assert not speech.microphone_open
    output = capsys.readouterr().out
    assert "Ready\nListening\nYou: what time is it\nAssistant: It's " in output


def test_run_shows_when_it_listens(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    speech = install_fake_speech(monkeypatch)
    speech.frames = [frame(0), frame(2), *[frame(1)] * 8, *[frame(0)] * 30]
    shown: list[Mapping[str, Any]] = []

    def record(server: DisplayServer) -> None:
        shown.append(server._server.panels["listening"].read())

    monkeypatch.setattr(DisplayServer, "refresh", record)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    settings = f'display.mode = "serve"\ndisplay.port = {port}\nspeech.wake_word = "okay_nabu"'

    assert cli.main(["--config", write_config(tmp_path, settings), "run"]) == 0

    assert shown == [
        {"listening": True, "wake_word": "Okay Nabu"},
        {"listening": False, "wake_word": "Okay Nabu"},
    ]


def test_run_speaks_announcements_and_slow_tool_notice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    speech = install_fake_speech(monkeypatch)
    speech.frames = [frame(0)]

    def fake_build_app(
        config: Config,
        *,
        announce: Callable[[str], None],
        on_slow_tool: Callable[[], None],
        panels: Sequence[Panel],
    ) -> FakeApp:
        on_slow_tool()
        announce("Timer done: pasta.")
        return FakeApp(lambda text: "")

    monkeypatch.setattr(cli, "build_app", fake_build_app)

    assert cli.main(["--config", write_config(tmp_path), "run"]) == 0

    assert speech.spoken == ["Let me look that up.", "Timer done: pasta."]
    alert = tone([660, 880, 660, 880]).samples
    np.testing.assert_array_equal(speech.played[1].samples, alert)


@pytest.mark.parametrize("command", ["run", "setup"])
def test_missing_voice_extra_exits_2(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    command: str,
) -> None:
    for library in VOICE_LIBRARIES:
        monkeypatch.setitem(sys.modules, library, None)

    assert cli.main(["--config", write_config(tmp_path), command]) == 2

    assert capsys.readouterr().err == (
        "Voice support is not installed. Run: pip install 'openassistant[voice]'\n"
    )


def test_run_uses_the_chosen_engine_and_pronunciations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    speech = install_fake_speech(monkeypatch)
    speech.frames = [frame(0)]

    def fake_build_app(
        config: Config,
        *,
        announce: Callable[[str], None],
        on_slow_tool: Callable[[], None],
        panels: Sequence[Panel],
    ) -> FakeApp:
        announce("Goethe is ready at 3:05.")
        return FakeApp(lambda text: "")

    monkeypatch.setattr(cli, "build_app", fake_build_app)
    settings = 'speech.tts_engine = "piper"\nspeech.pronunciations.Goethe = "Gurta"'

    assert cli.main(["--config", write_config(tmp_path, settings), "run"]) == 0

    assert speech.built["PiperSynthesizer"] == (
        "en_US-ljspeech-medium",
        tmp_path / "data" / "voices",
    )
    assert "KokoroSynthesizer" not in speech.built
    assert speech.spoken == ["Gurta is ready at 3 oh 5."]


@pytest.mark.parametrize(
    ("engine", "built", "files"),
    [
        (
            "kokoro",
            "KokoroSynthesizer",
            ["kokoro/model.onnx", "kokoro/af_heart.bin", "kokoro/tokenizer.json"],
        ),
        (
            "piper",
            "PiperSynthesizer",
            ["voices/en_US-ljspeech-medium.onnx", "voices/en_US-ljspeech-medium.onnx.json"],
        ),
    ],
)
def test_setup_creates_both_models_and_prints_their_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    engine: str,
    built: str,
    files: list[str],
) -> None:
    speech = install_fake_speech(monkeypatch)
    config = write_config(tmp_path, f'speech.tts_engine = "{engine}"')

    assert cli.main(["--config", config, "setup"]) == 0

    assert set(speech.built) == {"WhisperTranscriber", built}
    output = capsys.readouterr().out
    assert str(tmp_path / "data" / "whisper" / "ggml-base.en.bin") in output
    voices = [line for line in output.splitlines() if line.startswith("Voice: ")]
    assert voices == [f"Voice: {tmp_path / 'data' / name}" for name in files]
    assert "Light model" not in output


def test_setup_downloads_the_light_model_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    speech = install_fake_speech(monkeypatch)
    directories: list[Path] = []
    monkeypatch.setattr(cli, "download_light_model", directories.append)
    config = write_config(tmp_path, light=True)

    assert cli.main(["--config", config, "setup"]) == 0

    assert directories == [tmp_path / "data" / "light"]
    assert f"Light model: {tmp_path / 'data' / 'light' / 'model.onnx'}\n" in capsys.readouterr().out

    def fail(directory: Path) -> None:
        raise OSError("The download failed")

    speech.built.clear()
    monkeypatch.setattr(cli, "download_light_model", fail)
    assert cli.main(["--config", config, "setup"]) == 1
    assert capsys.readouterr().err == "The download failed\n"
    assert speech.built == {}


@pytest.mark.parametrize("command", ["run", "setup"])
@pytest.mark.parametrize("error_type", [OSError, ValueError])
def test_speech_model_that_does_not_load_exits_1(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    command: str,
    error_type: type[Exception],
) -> None:
    install_fake_speech(monkeypatch)

    def fail(*args: object) -> object:
        raise error_type("the model is broken")

    monkeypatch.setattr(cli, "WhisperTranscriber", fail)

    assert cli.main(["--config", write_config(tmp_path), command]) == 1

    assert capsys.readouterr().err == "Could not load the speech models: the model is broken\n"


def prepare_healthy_system(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FakeSpeech:
    speech = install_fake_speech(monkeypatch)
    speech.frames = [frame(1)] * 32
    for name in (
        "whisper/ggml-base.en.bin",
        "kokoro/model.onnx",
        "kokoro/af_heart.bin",
        "kokoro/tokenizer.json",
    ):
        path = tmp_path / "data" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()

    monkeypatch.setattr(cli, "is_whisper_model", lambda path: True)

    def get(url: str, timeout: float, trust_env: bool) -> httpx.Response:
        assert url == "http://127.0.0.1:1/v1/models"
        assert trust_env is False
        return httpx.Response(200, request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx, "get", get)
    sounddevice = ModuleType("sounddevice")
    setattr(sounddevice, "query_devices", lambda kind: {"name": kind})  # noqa: B010
    monkeypatch.setitem(sys.modules, "sounddevice", sounddevice)
    return speech


def test_doctor_passes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    prepare_healthy_system(tmp_path, monkeypatch)

    assert cli.main(["--config", write_config(tmp_path), "doctor"]) == 0

    output = capsys.readouterr().out.splitlines()
    assert len(output) == 6
    assert all(line.startswith("ok ") for line in output)


@pytest.mark.parametrize("signed_in", [True, False])
def test_doctor_checks_claude_when_it_is_enabled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    signed_in: bool,
) -> None:
    prepare_healthy_system(tmp_path, monkeypatch)
    monkeypatch.setattr(cli, "is_signed_in", lambda: signed_in)
    config = write_config(tmp_path, "claude.enabled = true")

    assert cli.main(["--config", config, "doctor"]) == (0 if signed_in else 1)

    output = capsys.readouterr().out
    assert "LLM server" not in output  # optional with Claude
    (line,) = [line for line in output.splitlines() if "Claude" in line]
    hint = "install Claude Code, then run: claude auth login"
    assert line == ("ok    Claude" if signed_in else f"FAIL  Claude: {hint}")


@pytest.mark.parametrize("damaged", ["Light model", "Whisper model", "voice"])
def test_doctor_reports_a_damaged_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    damaged: str,
) -> None:
    def fail(*args: object) -> object:
        raise OSError("damaged")

    prepare_healthy_system(tmp_path, monkeypatch)
    if damaged == "Whisper model":
        monkeypatch.setattr(cli, "is_whisper_model", lambda path: False)
    elif damaged == "voice":
        monkeypatch.setattr(cli, "KokoroSynthesizer", fail)
    config = write_config(tmp_path, light=damaged == "Light model")

    assert cli.main(["--config", config, "doctor"]) == 1

    failed = [line for line in capsys.readouterr().out.splitlines() if line.startswith("FAIL")]
    if damaged == "Light model":
        assert failed == ["FAIL  Light model: openassistant setup"]
    else:
        hint = "delete damaged files, then run: openassistant setup"
        assert failed == [f"FAIL  Speech models: {hint}"]


def test_doctor_reports_a_silent_microphone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    speech = prepare_healthy_system(tmp_path, monkeypatch)
    speech.frames = [frame(0)] * 32

    assert cli.main(["--config", write_config(tmp_path), "doctor"]) == 1

    failed = [line for line in capsys.readouterr().out.splitlines() if line.startswith("FAIL")]
    assert failed == [
        "FAIL  Microphone: allow microphone access for the terminal in System Settings, "
        "Privacy & Security"
    ]


def test_doctor_reports_every_failing_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    for library in VOICE_LIBRARIES:
        monkeypatch.setitem(sys.modules, library, None)

    def get(url: str, timeout: float, trust_env: bool) -> httpx.Response:
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(httpx, "get", get)
    config = write_config(tmp_path, "plugin_settings.web_search.nope = 1", light=True)

    assert cli.main(["--config", config, "doctor"]) == 1

    output = capsys.readouterr().out.splitlines()
    assert [line.split(":")[0] for line in output] == [
        "FAIL  Plugins",
        "FAIL  LLM server",
        "FAIL  Light model",
        "FAIL  Speech models",
        "FAIL  Speaker",
        "FAIL  Microphone",
    ]


class FakeWindow:
    """Stands in for `cli.window`, and records when it was opened and closed."""

    def __init__(self) -> None:
        self.opened: list[tuple[str, Path]] = []
        self.closed = 0
        self.panels: list[str] = []

    @contextmanager
    def __call__(self, url: str, layout: Path) -> Iterator[None]:
        self.opened.append((url, layout))
        response = httpx.get(f"{url}/panels", trust_env=False)
        self.panels = [panel["name"] for panel in response.json()["panels"]]
        try:
            yield
        finally:
            self.closed += 1


def install_fake_window(monkeypatch: pytest.MonkeyPatch) -> FakeWindow:
    window = FakeWindow()
    monkeypatch.setattr(cli, "window", window)
    return window


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port: int = sock.getsockname()[1]
        return port


@pytest.mark.parametrize("command", ["text", "run"])
def test_display_option_opens_and_closes_the_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    install_fake_speech(monkeypatch)
    window = install_fake_window(monkeypatch)
    monkeypatch.setattr("sys.stdin", io.StringIO("what time is it\n"))
    port = free_port()
    config = write_config(tmp_path, f"[display]\nport = {port}")

    assert cli.main(["--config", config, command, "--display"]) == 0

    assert window.opened == [(f"http://127.0.0.1:{port}", tmp_path / "data" / "window.ini")]
    assert "conversation" in window.panels
    assert window.closed == 1


@pytest.mark.parametrize("command", ["text", "run"])
def test_without_the_display_option_there_is_no_window_and_no_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    def fail(*args: object) -> object:
        raise AssertionError("No port must be opened")

    install_fake_speech(monkeypatch)
    window = install_fake_window(monkeypatch)
    monkeypatch.setattr("openassistant.app.DisplayServer", fail)
    monkeypatch.setattr("sys.stdin", io.StringIO("what time is it\n"))
    config = write_config(tmp_path, f"[display]\nport = {free_port()}")

    assert cli.main(["--config", config, command]) == 0

    assert window.opened == []


def test_text_without_a_window_when_the_port_is_taken(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    window = install_fake_window(monkeypatch)
    monkeypatch.setattr("sys.stdin", io.StringIO("what time is it\n"))

    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        taken.listen()
        port = taken.getsockname()[1]
        config = write_config(tmp_path, f"[display]\nport = {port}")
        assert cli.main(["--config", config, "text", "--display"]) == 0

    assert capsys.readouterr().out.startswith("It's ")
    assert window.opened == []
    warnings = [record for record in caplog.records if record.levelno == logging.WARNING]
    assert any(f"port {port} cannot be used" in record.getMessage() for record in warnings)


def test_display_without_the_window_library_exits_2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setitem(sys.modules, "openassistant.window.main", None)

    assert cli.main(["--config", write_config(tmp_path), "display"]) == 2

    assert capsys.readouterr().err == (
        "The display window is not installed. Run: pip install 'openassistant[window]'\n"
    )


def test_import_and_text_mode_need_no_voice_library(tmp_path: Path) -> None:
    optional = (*VOICE_LIBRARIES, "PySide6")
    script = f"""
import sys
from openassistant.cli import main
loaded = [name for name in {optional!r} if name in sys.modules]
assert not loaded, loaded
for name in {optional!r}:
    sys.modules[name] = None
sys.exit(main(sys.argv[1:]))
"""
    result = subprocess.run(
        [sys.executable, "-c", script, "--config", write_config(tmp_path), "text"],
        input="what time is it\n",
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.startswith("It's ")
