from pathlib import Path

import pytest

from murmur.config import DEFAULT_CONFIG_TEXT, Config, ConfigError, load_config, parse_config


def test_default_file_parses_to_defaults() -> None:
    assert parse_config(DEFAULT_CONFIG_TEXT) == Config()


def test_first_load_writes_the_default_file(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "config.toml"
    assert load_config(path) == Config()
    assert path.read_text() == DEFAULT_CONFIG_TEXT


def test_values_are_read() -> None:
    config = parse_config(
        """
        hotkey = "f13"
        vocabulary = ["Kubernetes", "Postgres"]
        [replacements]
        jason = "JSON"
        [llm]
        base_url = "http://localhost:11434/v1/"
        model = "llama3.2"
        """
    )
    assert config.hotkey == "f13"
    assert config.vocabulary == ("Kubernetes", "Postgres")
    assert config.replacements == {"jason": "JSON"}
    assert config.llm.base_url == "http://localhost:11434/v1"
    assert config.llm.enabled


@pytest.mark.parametrize(
    "text",
    [
        "hotkeyy = 'f13'",
        "cleanup = 'yes'",
        "streaming = 1",
        "hotkey = 3",
        "vocabulary = 'Kubernetes'",
        "vocabulary = [1]",
        "[replacements]\na = 1",
        "[llm]\nurl = 'x'",
        "[llm]\ntimeout_seconds = 0",
        "[llm]\ntimeout_seconds = true",
    ],
)
def test_bad_settings_are_rejected(text: str) -> None:
    with pytest.raises(ConfigError):
        parse_config(text)
