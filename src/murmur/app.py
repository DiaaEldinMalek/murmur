"""The menu bar app: wires the key, the microphone, Whisper and the paste together."""

from __future__ import annotations

import queue
import subprocess
import sys
import threading
import time
import traceback
from collections.abc import Callable
from enum import Enum

import rumps
from AppKit import NSApplication, NSSound

from murmur import history, permissions
from murmur.audio import (
    SAMPLE_RATE,
    MicrophoneError,
    Recorder,
    Samples,
    has_speech,
    input_device_names,
)
from murmur.cleanup import clean
from murmur.config import CONFIG_PATH, Config
from murmur.history import HISTORY_PATH
from murmur.hotkey import Action, HotkeyListener
from murmur.paste import paste, write_clipboard
from murmur.transcribe import Transcriber

# A recording left running is stopped after this long; streaming types as it
# goes, so it can run much longer.
MAX_RECORDING_SECONDS: dict[bool, int] = {False: 300, True: 3600}
_ACCESSORY_POLICY = 1  # NSApplicationActivationPolicyAccessory: no Dock icon


def log(message: str) -> None:
    """One timestamped line on stderr, so the terminal shows what Murmur is doing."""
    print(f"{time.strftime('%H:%M:%S')}  {message}", file=sys.stderr, flush=True)


class Status(Enum):
    LOADING = "loading"
    IDLE = "idle"
    RECORDING = "recording"
    TRANSCRIBING = "transcribing"
    ERROR = "error"


# What the menu bar shows, and the line at the top of the menu.
TITLES: dict[Status, str] = {
    Status.LOADING: "m…",
    Status.IDLE: "m",
    Status.RECORDING: "● m",
    Status.TRANSCRIBING: "m…",
    Status.ERROR: "m!",
}
DESCRIPTIONS: dict[Status, str] = {
    Status.LOADING: "Loading the speech model…",
    Status.IDLE: "Ready",
    Status.RECORDING: "Listening…",
    Status.TRANSCRIBING: "Transcribing…",
    Status.ERROR: "Error",
}
SOUNDS: dict[Action, str] = {Action.START: "Tink", Action.STOP: "Pop", Action.CANCEL: "Bottle"}


class MurmurApp(rumps.App):
    def __init__(self, config: Config) -> None:
        super().__init__("Murmur", title=TITLES[Status.LOADING], quit_button="Quit Murmur")
        self._config = config
        self._cleanup_enabled = config.cleanup
        self._recorder = Recorder(
            config.input_device, self._on_phrase if config.streaming else None
        )
        self._max_seconds = MAX_RECORDING_SECONDS[config.streaming]
        self._transcriber = Transcriber(config)
        self._listener = HotkeyListener(config.hotkey, self._actions_put)
        self._status = Status.LOADING
        self._detail = ""
        self._last_text = ""
        self._model_ready = threading.Event()

        # Key events arrive on the listener thread, which must return at once.
        # Recorder start/stop runs on one thread, transcription on another, so
        # a new recording can begin while the previous one is still being typed.
        self._actions: queue.Queue[Action] = queue.Queue()
        self._jobs: queue.Queue[Samples] = queue.Queue()
        self._handlers: dict[Action, Callable[[], None]] = {
            Action.START: self._start_recording,
            Action.STOP: self._finish_recording,
            Action.CANCEL: self._cancel_recording,
        }

        self._status_item = rumps.MenuItem(DESCRIPTIONS[Status.LOADING])
        self._cleanup_item = rumps.MenuItem("Clean up dictation", callback=self._toggle_cleanup)
        self._cleanup_item.state = int(self._cleanup_enabled)
        key = config.hotkey.replace("_", " ")
        self.menu = [
            self._status_item,
            rumps.MenuItem(f"Hold {key} to talk, tap to lock, Esc cancels"),
            None,
            rumps.MenuItem("Copy last dictation", callback=self._copy_last),
            self._cleanup_item,
            None,
            rumps.MenuItem("Edit settings…", callback=lambda _: _open(str(CONFIG_PATH))),
            rumps.MenuItem("Show history…", callback=lambda _: _open(str(HISTORY_PATH))),
            rumps.MenuItem("Permissions…", callback=self._show_permissions),
            None,
        ]
        self._ticker = rumps.Timer(self._tick, 0.15)

    def announce(self) -> None:
        """Say what is configured and what is missing before anything starts."""
        config = self._config
        key = config.hotkey.replace("_", " ")
        microphone = config.input_device or "system default"
        log(f"Murmur starting. Settings: {CONFIG_PATH}")
        log(f"microphone: {microphone} (available: {', '.join(input_device_names())})")
        for permission in permissions.PERMISSIONS:
            state = "granted" if permission.granted() else "MISSING, grant it and restart"
            log(f"permission {permission.name}: {state}")
        log(f"loading speech model {config.model} ...")
        mode = "on, each phrase is typed when you pause" if config.streaming else "off"
        log(f"streaming: {mode}")
        log(f"hold {key} to talk, tap it to lock, Esc cancels. Ctrl+C here quits.")
        log('look for "m" in the menu bar (it can hide behind the notch if the bar is full)')

    def start(self) -> None:
        NSApplication.sharedApplication().setActivationPolicy_(_ACCESSORY_POLICY)
        self.announce()
        for permission in permissions.missing():
            permission.request()
        threading.Thread(target=self._load_model, daemon=True).start()
        threading.Thread(target=self._run_actions, daemon=True).start()
        threading.Thread(target=self._run_jobs, daemon=True).start()
        self._listener.start()
        self._ticker.start()
        self.run()

    # --- main thread -------------------------------------------------------

    def _tick(self, _timer: rumps.Timer) -> None:
        """Mirror worker-thread state into the menu bar; AppKit is main-thread only."""
        self.title = TITLES[self._status]
        line = DESCRIPTIONS[self._status]
        self._status_item.title = f"{line}: {self._detail}" if self._detail else line
        if self._recorder.recording and self._recorder.seconds() > self._max_seconds:
            self._listener.reset()
            self._actions.put(Action.STOP)

    def _toggle_cleanup(self, item: rumps.MenuItem) -> None:
        self._cleanup_enabled = not self._cleanup_enabled
        item.state = int(self._cleanup_enabled)

    def _copy_last(self, _item: rumps.MenuItem) -> None:
        if self._last_text:
            write_clipboard(self._last_text)

    def _show_permissions(self, _item: rumps.MenuItem) -> None:
        missing = permissions.missing()
        if not missing:
            rumps.alert("Murmur", "All three permissions are granted.")
            return
        lines = "\n".join(f"{p.name}: needed {p.why}" for p in missing)
        rumps.alert(
            "Murmur needs permissions",
            f"{lines}\n\nGrant them to the app you started Murmur from (your terminal), "
            "then restart Murmur. System Settings will open now.",
        )
        _open(permissions.settings_url(missing[0]))

    # --- worker threads ----------------------------------------------------

    def _actions_put(self, action: Action) -> None:
        self._actions.put(action)

    def _set(self, status: Status, detail: str = "") -> None:
        self._status, self._detail = status, detail

    def _idle(self) -> None:
        """Back to rest, unless a recording or a queued job says otherwise."""
        if self._recorder.recording:
            self._set(Status.RECORDING)
        elif not self._model_ready.is_set():
            self._set(Status.LOADING)
        else:
            self._set(Status.IDLE)

    def _play(self, action: Action) -> None:
        if self._config.sounds:
            sound = NSSound.soundNamed_(SOUNDS[action])
            if sound is not None:
                sound.play()

    def _load_model(self) -> None:
        started = time.monotonic()
        try:
            self._transcriber.warm_up()
        except Exception as error:  # noqa: BLE001 - shown to the user, app stays up
            traceback.print_exc()
            log(f"ERROR could not load {self._config.model}: {error}")
            self._set(Status.ERROR, f"could not load {self._config.model}: {error}")
            return
        self._model_ready.set()
        log(f"model loaded in {time.monotonic() - started:.1f}s. Ready.")
        if self._status is Status.LOADING:
            self._idle()

    def _run_actions(self) -> None:
        while True:
            action = self._actions.get()
            try:
                self._handlers[action]()
            except Exception as error:  # noqa: BLE001
                traceback.print_exc()
                log(f"ERROR {error}")
                self._listener.reset()
                self._set(Status.ERROR, str(error))

    def _start_recording(self) -> None:
        try:
            self._recorder.start()
        except MicrophoneError as error:
            log(f"ERROR microphone: {error}")
            self._listener.reset()
            self._set(Status.ERROR, f"microphone: {error}")
            return
        self._play(Action.START)
        self._set(Status.RECORDING)
        log("key down: recording ...")

    def _on_phrase(self, samples: Samples) -> None:
        """Streaming: a phrase ended in a pause. Called on the audio thread."""
        if has_speech(samples):
            log(f"pause: transcribing a {len(samples) / SAMPLE_RATE:.1f}s phrase ...")
            self._jobs.put(samples)

    def _finish_recording(self) -> None:
        if not self._recorder.recording:
            return
        total = self._recorder.seconds()
        samples = self._recorder.stop()
        self._play(Action.STOP)
        if not has_speech(samples):
            if self._config.streaming and total > len(samples) / SAMPLE_RATE:
                log(f"stopped after {total:.1f}s")
            else:
                log(f"stopped after {total:.1f}s: too short or silent, nothing to transcribe")
            if self._jobs.empty():
                self._idle()
            return
        waiting = "" if self._model_ready.is_set() else " (waiting for the model to load)"
        log(f"stopped after {total:.1f}s: transcribing{waiting} ...")
        self._set(Status.TRANSCRIBING)
        self._jobs.put(samples)

    def _cancel_recording(self) -> None:
        if not self._recorder.recording:
            return
        self._recorder.stop()
        dropped = 0
        while True:  # phrases still waiting to be typed go too
            try:
                self._jobs.get_nowait()
                dropped += 1
            except queue.Empty:
                break
        self._play(Action.CANCEL)
        extra = f" along with {dropped} phrase(s) not yet typed" if dropped else ""
        log(f"cancelled with Esc, recording discarded{extra}")
        self._idle()

    def _run_jobs(self) -> None:
        while True:
            samples = self._jobs.get()
            try:
                self._dictate(samples)
            except Exception as error:  # noqa: BLE001
                traceback.print_exc()
                log(f"ERROR {error}")
                self._set(Status.ERROR, str(error))
            else:
                if self._jobs.empty():
                    self._idle()

    def _dictate(self, samples: Samples) -> None:
        self._model_ready.wait()
        started = time.monotonic()
        raw = self._transcriber.transcribe(samples)
        config = self._config
        if config.cleanup != self._cleanup_enabled:
            from dataclasses import replace

            config = replace(config, cleanup=self._cleanup_enabled)
        text = clean(raw, config)
        took = time.monotonic() - started
        log(f"heard ({took:.2f}s): {raw!r}")
        if not text:
            log("nothing left after cleanup, nothing pasted")
            return
        self._last_text = text
        # A trailing space lets the next dictation follow on naturally.
        paste(text + ("" if text.endswith("\n") else " "), restore=config.restore_clipboard)
        log(f"pasted: {text!r}")
        seconds = len(samples) / SAMPLE_RATE
        if config.history:
            history.record(raw, text, seconds)


def _open(target: str) -> None:
    subprocess.run(["open", target], check=False)
