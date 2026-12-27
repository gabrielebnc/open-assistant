"""The `openassistant` command. The only module that prints and that picks the audio classes."""

import argparse
import logging
import sys
import threading
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path

import httpx
import numpy as np
from pydantic import ValidationError

from openassistant.app import App, build_app, light_model_dir
from openassistant.claude.connector import is_signed_in
from openassistant.config import DEFAULT_CONFIG_PATH, Config, load_config
from openassistant.contracts import FRAME_SAMPLES, SAMPLE_RATE, Synthesizer
from openassistant.display.launcher import WINDOW_MISSING, window
from openassistant.display.listening import Listening
from openassistant.light.encoder import (
    download_light_model,
    light_model_files,
    light_model_is_ready,
)
from openassistant.registry import load_plugins
from openassistant.speech.kokoro import KokoroSynthesizer, kokoro_files
from openassistant.speech.microphone import MicrophoneSource
from openassistant.speech.piper import PiperSynthesizer
from openassistant.speech.player import SpeakerPlayer, tone
from openassistant.speech.recorder import UtteranceRecorder
from openassistant.speech.spoken_text import SpokenText
from openassistant.speech.stt import WhisperTranscriber, is_whisper_model, whisper_model_path
from openassistant.speech.vad import SileroVad
from openassistant.speech.wake import MicroWakeWordDetector
from openassistant.voice_loop import VoiceLoop

logger = logging.getLogger(__name__)

_SLOW_TOOL_NOTICE = "Let me look that up."
_VOICE_MISSING = "Voice support is not installed. Run: pip install 'openassistant[voice]'"
_SERVER_TIMEOUT = 5.0


def main(argv: Sequence[str] | None = None) -> int:
    """Run one command and return its exit status."""
    args = _build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    try:
        config = load_config(args.config)
    except (OSError, ValueError) as error:
        return _config_error(f"{args.config or DEFAULT_CONFIG_PATH}: {_describe(error)}")
    if getattr(args, "display", False):
        display = config.display.model_copy(update={"mode": "window"})
        config = config.model_copy(update={"display": display})
    command: Callable[[Config], int] = args.run_command
    return command(config)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="openassistant", description="A local voice assistant.")
    parser.add_argument("--config", type=Path, metavar="PATH", help="configuration file")
    parser.add_argument("-v", "--verbose", action="store_true", help="log debug messages")
    commands = parser.add_subparsers(required=True, metavar="command")
    for name, command, description in (
        ("run", _run, "listen and answer by voice"),
        ("text", _text, "answer typed requests"),
        ("display", _display, "open the window of a running assistant"),
        ("setup", _setup, "download the speech models"),
        ("doctor", _doctor, "check that everything works"),
    ):
        subparser = commands.add_parser(name, help=description, description=description)
        subparser.set_defaults(run_command=command)
        if command in (_run, _text):
            subparser.add_argument("--display", action="store_true", help="also open the window")
    return parser


def _describe(error: Exception) -> str:
    """The error on one line."""
    if isinstance(error, ValidationError):
        return "; ".join(
            f"{'.'.join(str(part) for part in item['loc'])}: {item['msg']}"
            for item in error.errors()
        )
    return str(error)


def _config_error(message: str) -> int:
    print(f"Configuration error: {message}", file=sys.stderr)
    return 2


def _speech_error(error: Exception) -> int:
    logger.debug("Could not load the speech models", exc_info=error)
    print(f"Could not load the speech models: {error}", file=sys.stderr)
    return 1


def _show(line: str) -> None:
    print(line, flush=True)


def _layout_file(config: Config) -> Path:
    return config.data_dir / "window.ini"


def _window(config: Config, app: App) -> AbstractContextManager[None]:
    """The window, if the configuration asks for one and the panels are served."""
    if config.display.mode == "window" and app.display:
        return window(app.display.url, _layout_file(config))
    return nullcontext()


def _display(config: Config) -> int:
    try:
        from openassistant.window.main import run
    except ImportError:
        logger.debug("Could not import the window library", exc_info=True)
        print(WINDOW_MISSING, file=sys.stderr)
        return 2
    return run(f"http://127.0.0.1:{config.display.port}", _layout_file(config))


def _text(config: Config) -> int:
    try:
        app = build_app(config, announce=_show, on_slow_tool=lambda: _show(_SLOW_TOOL_NOTICE))
    except ValueError as error:
        return _config_error(_describe(error))
    with app, _window(config, app):
        interactive = sys.stdin.isatty()
        try:
            while True:
                if interactive:
                    print("> ", end="", flush=True)
                line = sys.stdin.readline()
                if not line:
                    break
                request = line.strip()
                if not request:
                    continue
                reply = app.assistant.handle(request)
                if reply:
                    _show(reply)
        except KeyboardInterrupt:
            pass
    return 0


def _whisper_dir(config: Config) -> Path:
    return config.data_dir / "whisper"


def _voices_dir(config: Config) -> Path:
    return config.data_dir / "voices"


def _whisper_file(config: Config) -> Path:
    return whisper_model_path(config.speech.stt_model, _whisper_dir(config))


def _kokoro_dir(config: Config) -> Path:
    return config.data_dir / "kokoro"


def _voice_files(config: Config) -> tuple[Path, ...]:
    speech = config.speech
    if speech.tts_engine == "kokoro":
        return kokoro_files(speech.kokoro_model, speech.kokoro_voice, _kokoro_dir(config))
    voice = _voices_dir(config) / f"{speech.piper_voice}.onnx"
    return voice, voice.with_name(f"{voice.name}.json")


def _synthesizer(config: Config) -> Synthesizer:
    """The engine that the configuration names. Creating it downloads what is missing."""
    speech = config.speech
    if speech.tts_engine == "kokoro":
        return KokoroSynthesizer(speech.kokoro_model, speech.kokoro_voice, _kokoro_dir(config))
    return PiperSynthesizer(speech.piper_voice, _voices_dir(config))


def _run(config: Config) -> int:
    try:
        return _run_voice(config)
    except KeyboardInterrupt:
        return 0
    except ImportError:
        logger.debug("Could not import a voice library", exc_info=True)
        print(_VOICE_MISSING, file=sys.stderr)
        return 2


def _run_voice(config: Config) -> int:
    """Build the speech parts, connect them to the assistant and listen until interrupted."""
    speech = config.speech
    _show("Loading speech models")
    source = MicrophoneSource()
    listening = Listening(speech.wake_word.replace("_", " ").title())

    def respond(text: str) -> str:
        return app.assistant.handle(text)  # `app` is built below, because it needs the loop

    def show_listening(is_listening: bool) -> None:
        listening.is_on = is_listening
        if app.display:
            app.display.refresh()

    try:
        # Kept in a variable: Python crashes if this detector is freed while an error is raised.
        wake = MicroWakeWordDetector(speech.wake_word, speech.wake_cutoff)
        loop = VoiceLoop(
            source=source,
            wake=wake,
            recorder=UtteranceRecorder(SileroVad()),
            transcriber=WhisperTranscriber(speech.stt_model, _whisper_dir(config)),
            synthesizer=SpokenText(_synthesizer(config), speech.pronunciations),
            player=SpeakerPlayer(),
            respond=respond,
            heard_chime=tone([880]),
            alert_chime=tone([660, 880, 660, 880]),
            on_status=_show,
            on_listening=show_listening,
        )
    except (OSError, ValueError) as error:
        return _speech_error(error)
    try:
        app = build_app(
            config,
            announce=loop.announce,
            on_slow_tool=lambda: loop.say(_SLOW_TOOL_NOTICE),
            panels=[listening.panel()],
        )
    except ValueError as error:
        return _config_error(_describe(error))
    with app, source, _window(config, app):
        loop.run(threading.Event())
    return 0


def _setup(config: Config) -> int:
    if config.light.enabled:
        directory = light_model_dir(config)
        try:
            download_light_model(directory)
        except OSError as error:
            print(error, file=sys.stderr)
            return 1
        for path in light_model_files(directory):
            _show(f"Light model: {path}")
    try:
        # Creating them downloads whatever is missing.
        WhisperTranscriber(config.speech.stt_model, _whisper_dir(config))
        _synthesizer(config)
    except ImportError:
        logger.debug("Could not import a voice library", exc_info=True)
        print(_VOICE_MISSING, file=sys.stderr)
        return 2
    except (OSError, ValueError) as error:
        return _speech_error(error)
    _show(f"Speech to text model: {_whisper_file(config)}")
    for path in _voice_files(config):
        _show(f"Voice: {path}")
    return 0


def _doctor(config: Config) -> int:
    try:
        plugins_loaded = _check_plugins(config)
    except ValueError as error:
        return _config_error(_describe(error))
    checks = (
        (
            "Plugins",
            plugins_loaded,
            "see the errors above and the plugin settings in the configuration",
        ),
        (
            ("Claude", is_signed_in(), "install Claude Code, then run: claude auth login")
            if config.claude.enabled
            else ("LLM server", _check_server(config), "run scripts/run-llm.sh")
        ),
        ("Light model", _check_light_model(config), "openassistant setup"),
        (
            "Speech models",
            _check_models(config),
            "delete damaged files, then run: openassistant setup",
        ),
        (
            "Speaker",
            _check_output(),
            "connect an output device and install openassistant[voice]",
        ),
        (
            "Microphone",
            _check_microphone(),
            "allow microphone access for the terminal in System Settings, Privacy & Security",
        ),
    )
    for name, passed, hint in checks:
        _show(f"ok    {name}" if passed else f"FAIL  {name}: {hint}")
    return 0 if all(passed for _, passed, _ in checks) else 1


def _ignore_announcement(text: str) -> None:
    return None


def _check_plugins(config: Config) -> bool:
    """Whether every enabled plugin starts. Raises ValueError for a wrong configuration."""
    loaded = True
    for name in config.enabled_plugins:
        # One at a time, because a plugin that fails to start is only skipped.
        registry = load_plugins(
            [name], config.plugin_settings, _ignore_announcement, config.data_dir
        )
        loaded = loaded and bool(registry.schemas())
        registry.close()
    if loaded:
        # Together, to find tools that two plugins both define.
        load_plugins(
            config.enabled_plugins, config.plugin_settings, _ignore_announcement, config.data_dir
        ).close()
    return loaded


def _check_server(config: Config) -> bool:
    try:
        url = f"{config.llm.base_url.rstrip('/')}/models"
        httpx.get(url, timeout=_SERVER_TIMEOUT, trust_env=False).raise_for_status()
    except (httpx.HTTPError, httpx.InvalidURL):
        logger.debug("The LLM server did not answer", exc_info=True)
        return False
    return True


def _check_light_model(config: Config) -> bool:
    return not config.light.enabled or light_model_is_ready(light_model_dir(config))


def _check_models(config: Config) -> bool:
    """Whether the files are present and whole. A damaged Whisper file is never loaded."""
    if not all(path.is_file() for path in (_whisper_file(config), *_voice_files(config))):
        return False
    try:
        if not is_whisper_model(_whisper_file(config)):
            return False
        _synthesizer(config)
    except (ImportError, OSError):
        logger.debug("Could not check the speech models", exc_info=True)
        return False
    return True


def _check_output() -> bool:
    try:
        import sounddevice

        sounddevice.query_devices(kind="output")
    except Exception:  # a missing library, PortAudio or device each raise their own type
        logger.debug("No output device", exc_info=True)
        return False
    return True


def _check_microphone() -> bool:
    """Whether 1 s of audio contains anything but zeros, which a denied microphone delivers."""
    heard = False
    try:
        with MicrophoneSource() as source:
            for _ in range(-(-SAMPLE_RATE // FRAME_SAMPLES)):
                frame = source.read(timeout=1.0)
                if frame is None:
                    break
                heard = heard or bool(np.any(frame))
    except Exception:  # a missing library, PortAudio or device each raise their own type
        logger.debug("Could not record from the microphone", exc_info=True)
        return False
    return heard
