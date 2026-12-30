"""Command line entry point."""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Callable
from pathlib import Path

from murmur.config import CONFIG_PATH, ConfigError, load_config


def _run(_args: argparse.Namespace) -> int:
    from murmur.app import MurmurApp

    MurmurApp(load_config()).start()
    return 0


def _doctor(_args: argparse.Namespace) -> int:
    from murmur import permissions
    from murmur.audio import MicrophoneError, find_input_device, input_device_names
    from murmur.hotkey import HOTKEY_NAMES

    config = load_config()
    problems = 0
    print(f"config      {CONFIG_PATH}")
    print(f"model       {config.model}")
    print(f"hotkey      {config.hotkey}")
    if config.hotkey not in HOTKEY_NAMES:
        problems += 1
        print(f"            NOT VALID: use one of {', '.join(HOTKEY_NAMES)}")
    llm = f"{config.llm.base_url} {config.llm.model}" if config.llm.enabled else "off"
    print(f"llm         {llm}")
    print("microphones")
    for name in input_device_names():
        print(f"            {name}")
    try:
        find_input_device(config.input_device)
    except MicrophoneError as error:
        problems += 1
        print(f"            NOT FOUND: {error}")
    print("permissions (for the app this terminal runs in)")
    for permission in permissions.PERMISSIONS:
        granted = permission.granted()
        problems += not granted
        mark = "ok     " if granted else "MISSING"
        print(f"            {mark} {permission.name}, {permission.why}")
    if problems:
        print("\nGrant missing permissions in System Settings > Privacy & Security, then rerun.")
    return 1 if problems else 0


def _transcribe(args: argparse.Namespace) -> int:
    from murmur.cleanup import clean
    from murmur.transcribe import Transcriber, read_wav

    config = load_config()
    samples = read_wav(Path(args.wav))
    started = time.monotonic()
    raw = Transcriber(config).transcribe(samples)
    print(raw if args.raw else clean(raw, config))
    took = time.monotonic() - started
    print(f"({len(samples) / 16_000:.1f}s audio, {took:.1f}s)", file=sys.stderr)
    return 0


COMMANDS: dict[str, Callable[[argparse.Namespace], int]] = {
    "run": _run,
    "doctor": _doctor,
    "transcribe": _transcribe,
}


def main() -> None:
    parser = argparse.ArgumentParser(prog="murmur", description="Local voice dictation for macOS.")
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("run", help="start the menu bar app (the default)")
    sub.add_parser("doctor", help="check config, microphones and permissions")
    transcribe = sub.add_parser("transcribe", help="transcribe a 16-bit WAV file")
    transcribe.add_argument("wav")
    transcribe.add_argument("--raw", action="store_true", help="skip cleanup")
    args = parser.parse_args()
    try:
        sys.exit(COMMANDS[args.command or "run"](args))
    except ConfigError as error:
        sys.exit(f"{CONFIG_PATH}: {error}")


if __name__ == "__main__":
    main()
