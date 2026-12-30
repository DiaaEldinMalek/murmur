"""The dictation key: hold to talk, or tap to lock recording on and tap again to stop.

`KeyMachine` is the pure state machine; `HotkeyListener` feeds it real key events.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from enum import Enum

TAP_SECONDS = 0.3


class State(Enum):
    IDLE = "idle"
    HELD = "held"  # key is down, recording
    LOCKED = "locked"  # key was tapped, recording hands-free


class Event(Enum):
    PRESS = "press"
    RELEASE = "release"
    CANCEL = "cancel"


class Action(Enum):
    START = "start"
    STOP = "stop"
    CANCEL = "cancel"


class KeyMachine:
    def __init__(self, tap_seconds: float = TAP_SECONDS) -> None:
        self.state = State.IDLE
        self._tap_seconds = tap_seconds
        self._pressed_at = 0.0
        self._handlers: dict[tuple[State, Event], Callable[[float], Action | None]] = {
            (State.IDLE, Event.PRESS): self._start,
            (State.HELD, Event.RELEASE): self._release,
            (State.LOCKED, Event.PRESS): self._stop,
            (State.HELD, Event.CANCEL): self._cancel,
            (State.LOCKED, Event.CANCEL): self._cancel,
        }

    def handle(self, event: Event, now: float) -> Action | None:
        """Advance on a key event. Anything not in the table (key repeat, the
        release that follows a stop) is ignored."""
        handler = self._handlers.get((self.state, event))
        return handler(now) if handler else None

    def reset(self) -> None:
        self.state = State.IDLE

    def _start(self, now: float) -> Action:
        self.state = State.HELD
        self._pressed_at = now
        return Action.START

    def _release(self, now: float) -> Action | None:
        if now - self._pressed_at < self._tap_seconds:
            self.state = State.LOCKED
            return None
        self.state = State.IDLE
        return Action.STOP

    def _stop(self, _now: float) -> Action:
        self.state = State.IDLE
        return Action.STOP

    def _cancel(self, _now: float) -> Action:
        self.state = State.IDLE
        return Action.CANCEL


HOTKEY_NAMES: tuple[str, ...] = (
    "right_option",
    "right_command",
    "right_control",
    "right_shift",
    *(f"f{n}" for n in range(13, 20)),
)


class HotkeyListener:
    """Watches the keyboard globally and calls `on_action` from the listener thread."""

    def __init__(self, hotkey: str, on_action: Callable[[Action], None]) -> None:
        from pynput import keyboard

        keys: dict[str, keyboard.Key] = {
            "right_option": keyboard.Key.alt_r,
            "right_command": keyboard.Key.cmd_r,
            "right_control": keyboard.Key.ctrl_r,
            "right_shift": keyboard.Key.shift_r,
            **{f"f{n}": getattr(keyboard.Key, f"f{n}") for n in range(13, 20)},
        }
        if hotkey not in keys:
            raise ValueError(f"hotkey must be one of: {', '.join(HOTKEY_NAMES)}")
        self._key = keys[hotkey]
        self._escape = keyboard.Key.esc
        self._machine = KeyMachine()
        self._on_action = on_action
        self._listener = keyboard.Listener(on_press=self._press, on_release=self._release)

    def start(self) -> None:
        self._listener.start()

    def stop(self) -> None:
        self._listener.stop()

    def reset(self) -> None:
        """Forget a recording that ended some other way (too long, an error)."""
        self._machine.reset()

    def _dispatch(self, event: Event) -> None:
        action = self._machine.handle(event, time.monotonic())
        if action is not None:
            self._on_action(action)

    def _press(self, key: object) -> None:
        if key == self._key:
            self._dispatch(Event.PRESS)
        elif key == self._escape:
            self._dispatch(Event.CANCEL)

    def _release(self, key: object) -> None:
        if key == self._key:
            self._dispatch(Event.RELEASE)
