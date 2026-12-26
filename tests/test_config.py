from pathlib import Path

import pytest
from pydantic import ValidationError

import openassistant.config
from openassistant.config import Config, load_config


def test_missing_default_file_gives_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(openassistant.config, "DEFAULT_CONFIG_PATH", tmp_path / "missing.toml")
    assert load_config() == Config()


def test_partial_file_overrides_only_its_keys(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_text('[llm]\nmodel = "other"\n', encoding="utf-8")
    config = load_config(path)
    assert config.llm.model == "other"
    assert config.llm.base_url == Config().llm.base_url
    assert config.speech == Config().speech
    assert config.enabled_plugins == Config().enabled_plugins


def test_unknown_key_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_text("unknown_key = 1\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        load_config(path)


def test_wake_cutoff_out_of_range_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_text("[speech]\nwake_cutoff = 1.5\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        load_config(path)


@pytest.mark.parametrize("line", ['mode = "fullscreen"', "port = 0"])
def test_bad_display_setting_is_rejected(tmp_path: Path, line: str) -> None:
    path = tmp_path / "config.toml"
    path.write_text(f"[display]\n{line}\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        load_config(path)


def test_claude_is_off_until_it_is_enabled(tmp_path: Path) -> None:
    assert not Config().claude.enabled
    path = tmp_path / "config.toml"
    path.write_text('[claude]\nenabled = true\nmodel = "opus"\neffort = "high"\n', encoding="utf-8")
    claude = load_config(path).claude
    assert (claude.enabled, claude.model, claude.effort) == (True, "opus", "high")


@pytest.mark.parametrize(
    "line", ['effort = "enormous"', 'model = ""', "request_timeout_seconds = 0"]
)
def test_bad_claude_setting_is_rejected(tmp_path: Path, line: str) -> None:
    path = tmp_path / "config.toml"
    path.write_text(f"[claude]\n{line}\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        load_config(path)


@pytest.mark.parametrize(
    "line",
    [
        'tts_engine = "espeak"',
        'kokoro_voice = "../af_heart"',
        'kokoro_voice = "jf_alpha"',  # Japanese
        'kokoro_model = "large"',
        'pronunciations = {"" = "nothing"}',
    ],
)
def test_bad_speech_setting_is_rejected(tmp_path: Path, line: str) -> None:
    path = tmp_path / "config.toml"
    path.write_text(f"[speech]\n{line}\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        load_config(path)


def test_explicit_missing_path_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "missing.toml")


def test_data_dir_tilde_is_expanded(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_text('data_dir = "~/models"\n', encoding="utf-8")
    assert load_config(path).data_dir == Path.home() / "models"


def test_example_config_matches_defaults() -> None:
    example = Path(__file__).parent.parent / "config.example.toml"
    assert load_config(example) == Config()
