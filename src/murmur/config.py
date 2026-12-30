"""User configuration, read from ~/.config/murmur/config.toml."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path

CONFIG_PATH = Path.home() / ".config" / "murmur" / "config.toml"
DATA_DIR = Path.home() / ".local" / "share" / "murmur"

DEFAULT_CONFIG_TEXT = """\
# Murmur configuration. Restart Murmur after editing.

# Key to dictate with. Hold it to talk, or tap it once to keep recording
# hands-free and tap again to finish. Esc cancels.
# One of: right_option, right_command, right_control, right_shift, f13 ... f19
hotkey = "right_option"

# Any MLX Whisper model on Hugging Face, or a local folder. Time is how long a
# short dictation takes to appear on an M4 MacBook Air.
#   mlx-community/whisper-base-mlx        0.4 s, 140 MB, fine for clear English
#   mlx-community/whisper-small-mlx       1.4 s, 480 MB, the default
#   mlx-community/whisper-large-v3-turbo  5.8 s, 1.6 GB, best for accents and other languages
model = "mlx-community/whisper-small-mlx"

# Spoken language as an ISO code ("en", "ar", "de"). Empty detects it per recording.
language = ""

# Microphone name (a substring is enough) as listed by `murmur doctor`.
# Empty uses the system default input.
input_device = ""

# Type each phrase as soon as you pause (about a second of silence), so text
# appears while you are still dictating. false waits until you finish.
streaming = true

# Remove "um", "uh" and stutters, turn "new line" / "new paragraph" into breaks.
cleanup = true

# Play a short sound when recording starts and stops.
sounds = true

# Put the clipboard back the way it was after pasting.
restore_clipboard = true

# Keep a local log of dictations in ~/.local/share/murmur/history.jsonl
history = true

# Words Whisper should know (names, jargon). Passed to the model as a hint.
vocabulary = []

# Exact replacements applied after transcription, case-insensitive.
[replacements]
# "jason" = "JSON"

# Optional rewrite by a local LLM that speaks the OpenAI chat API
# (Ollama, LM Studio, llama.cpp server). Off unless base_url is set.
[llm]
base_url = ""          # e.g. "http://localhost:11434/v1"
model = ""             # e.g. "llama3.2"
timeout_seconds = 8
"""


@dataclass(frozen=True)
class LlmConfig:
    base_url: str = ""
    model: str = ""
    timeout_seconds: float = 8.0

    @property
    def enabled(self) -> bool:
        return bool(self.base_url and self.model)


@dataclass(frozen=True)
class Config:
    hotkey: str = "right_option"
    model: str = "mlx-community/whisper-small-mlx"
    language: str = ""
    input_device: str = ""
    streaming: bool = True
    cleanup: bool = True
    sounds: bool = True
    restore_clipboard: bool = True
    history: bool = True
    vocabulary: tuple[str, ...] = ()
    replacements: dict[str, str] = field(default_factory=dict)
    llm: LlmConfig = field(default_factory=LlmConfig)


class ConfigError(ValueError):
    """The config file has a key or value Murmur cannot use."""


def _check(name: str, value: object, *expected: type) -> None:
    # bool is an int in Python; never accept it where a number is expected.
    wrong_bool = isinstance(value, bool) and bool not in expected
    if wrong_bool or not isinstance(value, expected):
        wanted = " or ".join(t.__name__ for t in expected)
        raise ConfigError(f"{name} must be {wanted}, got {value!r}")


def parse_config(text: str) -> Config:
    raw = tomllib.loads(text)
    known = {f.name for f in fields(Config)}
    unknown = sorted(set(raw) - known)
    if unknown:
        raise ConfigError(f"unknown setting(s): {', '.join(unknown)}")

    defaults = Config()
    for name in ("hotkey", "model", "language", "input_device"):
        _check(name, raw.get(name, getattr(defaults, name)), str)
    for name in ("streaming", "cleanup", "sounds", "restore_clipboard", "history"):
        _check(name, raw.get(name, getattr(defaults, name)), bool)

    vocabulary = raw.get("vocabulary", [])
    _check("vocabulary", vocabulary, list)
    for word in vocabulary:
        _check("vocabulary entry", word, str)

    replacements = raw.get("replacements", {})
    _check("replacements", replacements, dict)
    for heard, written in replacements.items():
        _check(f"replacements.{heard}", written, str)

    llm_raw = raw.get("llm", {})
    _check("llm", llm_raw, dict)
    unknown_llm = sorted(set(llm_raw) - {f.name for f in fields(LlmConfig)})
    if unknown_llm:
        raise ConfigError(f"unknown llm setting(s): {', '.join(unknown_llm)}")
    _check("llm.base_url", llm_raw.get("base_url", ""), str)
    _check("llm.model", llm_raw.get("model", ""), str)
    timeout = llm_raw.get("timeout_seconds", 8)
    _check("llm.timeout_seconds", timeout, int, float)
    if timeout <= 0:
        raise ConfigError("llm.timeout_seconds must be positive")

    return Config(
        hotkey=raw.get("hotkey", defaults.hotkey),
        model=raw.get("model", defaults.model),
        language=raw.get("language", defaults.language),
        input_device=raw.get("input_device", defaults.input_device),
        streaming=raw.get("streaming", defaults.streaming),
        cleanup=raw.get("cleanup", defaults.cleanup),
        sounds=raw.get("sounds", defaults.sounds),
        restore_clipboard=raw.get("restore_clipboard", defaults.restore_clipboard),
        history=raw.get("history", defaults.history),
        vocabulary=tuple(vocabulary),
        replacements=dict(replacements),
        llm=LlmConfig(
            base_url=llm_raw.get("base_url", "").rstrip("/"),
            model=llm_raw.get("model", ""),
            timeout_seconds=float(timeout),
        ),
    )


def load_config(path: Path = CONFIG_PATH) -> Config:
    """Read the config, writing the commented default file the first time."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(DEFAULT_CONFIG_TEXT)
    return parse_config(path.read_text())
