"""Typed configuration loaded from a TOML file."""

import tomllib
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field

DEFAULT_CONFIG_PATH = Path("~/.config/openassistant/config.toml").expanduser()
DEFAULT_DATA_DIR = Path("~/.local/share/openassistant").expanduser()


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class LLMConfig(_Section):
    base_url: str = "http://127.0.0.1:8642/v1"
    model: str = "local"
    temperature: float = 0.2
    max_tokens: int = 300
    timeout_seconds: float = 60.0
    history_seconds: float = 300.0


class ClaudeConfig(_Section):
    enabled: bool = False
    model: str = Field(default="haiku", min_length=1)
    effort: Literal["low", "medium", "high", "xhigh", "max"] = "low"
    request_timeout_seconds: float = Field(default=20.0, gt=0)
    session_timeout_seconds: float = Field(default=180.0, gt=0)
    rate_limit_pause_seconds: float = Field(default=900.0, ge=0)


class LightConfig(_Section):
    enabled: bool = True
    threshold: float = Field(default=0.6, gt=0, lt=1)


class SpeechConfig(_Section):
    wake_word: Literal["hey_jarvis", "hey_mycroft", "okay_nabu", "alexa"] = "hey_jarvis"
    wake_cutoff: float = Field(default=0.8, gt=0, lt=1)
    stt_model: str = "base.en"
    tts_engine: Literal["kokoro", "piper"] = "kokoro"
    kokoro_voice: str = Field(default="af_heart", pattern="^[ab][fm]_[a-z]+$")
    kokoro_model: Literal["full", "small"] = "full"
    piper_voice: str = "en_US-ljspeech-medium"
    pronunciations: dict[Annotated[str, Field(min_length=1)], str] = Field(default_factory=dict)


class DisplayConfig(_Section):
    mode: Literal["off", "serve", "window"] = "off"
    port: int = Field(default=8643, ge=1, le=65535)


class Config(_Section):
    data_dir: Annotated[Path, AfterValidator(Path.expanduser)] = DEFAULT_DATA_DIR
    enabled_plugins: tuple[str, ...] = ("clock", "timers", "lists", "web_search")
    claude: ClaudeConfig = ClaudeConfig()
    display: DisplayConfig = DisplayConfig()
    light: LightConfig = LightConfig()
    llm: LLMConfig = LLMConfig()
    speech: SpeechConfig = SpeechConfig()
    plugin_settings: dict[str, dict[str, Any]] = Field(default_factory=dict)


def load_config(path: Path | None = None) -> Config:
    """Load `path`, or the default file. A missing default file means default settings."""
    if path is None:
        if not DEFAULT_CONFIG_PATH.exists():
            return Config()
        path = DEFAULT_CONFIG_PATH
    with path.open("rb") as file:
        return Config.model_validate(tomllib.load(file))
