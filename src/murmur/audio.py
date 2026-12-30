"""Microphone capture: 16 kHz mono float32, which is what Whisper takes."""

from __future__ import annotations

import threading
from collections.abc import Callable

import numpy as np
import numpy.typing as npt
import sounddevice as sd

SAMPLE_RATE = 16_000
MIN_SECONDS = 0.35
# Below this the recording is silence (muted mic, key hit by accident) and
# Whisper would make something up.
SILENCE_RMS = 0.0015

Samples = npt.NDArray[np.float32]


class MicrophoneError(RuntimeError):
    """The microphone could not be opened."""


def find_input_device(name: str) -> int | None:
    """Index of the first input device whose name contains `name`; None for the default."""
    if not name:
        return None
    for index, device in enumerate(sd.query_devices()):
        if device["max_input_channels"] > 0 and name.lower() in str(device["name"]).lower():
            return index
    raise MicrophoneError(f"no input device matching {name!r}; run `murmur doctor` to list them")


def input_device_names() -> list[str]:
    return [str(d["name"]) for d in sd.query_devices() if d["max_input_channels"] > 0]


def has_speech(samples: Samples) -> bool:
    if samples.size < int(MIN_SECONDS * SAMPLE_RATE):
        return False
    return float(np.sqrt(np.mean(np.square(samples)))) >= SILENCE_RMS


class Segmenter:
    """Cuts a live audio stream into phrases at the speaker's pauses.

    Feed it audio as it arrives; it returns each phrase once the pause after
    it is long enough. Nothing spoken is dropped: only silence between phrases
    is, and `flush` hands back whatever is still buffered when recording ends.
    """

    FRAME = 480  # 30 ms at 16 kHz
    _MIN_THRESHOLD = 0.004
    _MIN_VOICED_FRAMES = 8  # less than a quarter second of sound is a click, not speech

    def __init__(self, pause_seconds: float = 0.8, max_seconds: float = 15.0) -> None:
        frame_seconds = self.FRAME / SAMPLE_RATE
        self._pause_frames = round(pause_seconds / frame_seconds)
        self._max_frames = round(max_seconds / frame_seconds)
        self._padding_frames = round(0.3 / frame_seconds)  # silence kept around a phrase
        self._search_frames = round(5.0 / frame_seconds)
        self._buffer: Samples = np.zeros(0, dtype=np.float32)
        self._levels: list[float] = []  # loudness of each whole frame in the buffer
        self._voiced: list[bool] = []
        self._floor = 0.002  # running estimate of the room's noise level

    def feed(self, chunk: Samples) -> list[Samples]:
        """Add audio; returns the phrases that are now complete, in order."""
        self._buffer = np.concatenate([self._buffer, chunk])
        for index in range(len(self._levels), len(self._buffer) // self.FRAME):
            frame = self._buffer[index * self.FRAME : (index + 1) * self.FRAME]
            level = float(np.sqrt(np.mean(np.square(frame))))
            voiced = level >= max(self._MIN_THRESHOLD, self._floor * 3)
            if not voiced:
                self._floor = 0.95 * self._floor + 0.05 * level
            self._levels.append(level)
            self._voiced.append(voiced)
        phrases: list[Samples] = []
        while (phrase := self._cut()) is not None:
            phrases.append(phrase)
        return phrases

    def flush(self) -> Samples:
        """Everything not yet returned; the segmenter is empty afterwards."""
        rest = self._buffer
        self._drop(len(self._levels))
        self._buffer = np.zeros(0, dtype=np.float32)
        return rest

    def _drop(self, frames: int) -> Samples:
        """Remove and return the first `frames` frames of the buffer."""
        cut = frames * self.FRAME
        removed, self._buffer = self._buffer[:cut], self._buffer[cut:]
        del self._levels[:frames], self._voiced[:frames]
        return removed

    def _cut(self) -> Samples | None:
        frames = len(self._voiced)
        voiced_frames = sum(self._voiced)
        if voiced_frames == 0:
            # Only silence so far: keep a little of it as lead-in, drop the rest.
            if frames > self._padding_frames:
                self._drop(frames - self._padding_frames)
            return None
        last_voiced = frames - 1 - self._voiced[::-1].index(True)
        silent_tail = frames - 1 - last_voiced
        if silent_tail >= self._pause_frames:
            end = last_voiced + 1 + self._padding_frames
            if voiced_frames < self._MIN_VOICED_FRAMES:
                self._drop(end)
                return None
            return self._drop(end)
        if frames >= self._max_frames:
            # Talking without a pause: cut at the quietest recent moment.
            start = frames - self._search_frames
            quietest = start + int(np.argmin(self._levels[start:]))
            return self._drop(max(quietest, 1))
        return None


class Recorder:
    """Records the microphone. With `on_phrase`, phrases are handed over as they
    are spoken and `stop` returns only the last, unfinished one."""

    def __init__(
        self, device_name: str = "", on_phrase: Callable[[Samples], None] | None = None
    ) -> None:
        self._device_name = device_name
        self._on_phrase = on_phrase
        self._segmenter: Segmenter | None = None
        self._chunks: list[Samples] = []
        self._samples_seen = 0
        self._lock = threading.Lock()
        self._stream: sd.InputStream | None = None

    @property
    def recording(self) -> bool:
        return self._stream is not None

    def start(self) -> None:
        if self._stream is not None:
            return
        with self._lock:
            self._chunks = []
            self._samples_seen = 0
            self._segmenter = Segmenter() if self._on_phrase else None
        try:
            stream = sd.InputStream(
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype="float32",
                device=find_input_device(self._device_name),
                callback=self._on_audio,
            )
            stream.start()
        except sd.PortAudioError as error:
            raise MicrophoneError(str(error)) from error
        self._stream = stream

    def stop(self) -> Samples:
        """Stop and return what was recorded and not yet handed to `on_phrase`."""
        stream, self._stream = self._stream, None
        if stream is not None:
            stream.stop()
            stream.close()
        with self._lock:
            if self._segmenter is not None:
                return self._segmenter.flush()
            chunks, self._chunks = self._chunks, []
        if not chunks:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(chunks).astype(np.float32, copy=False)

    def seconds(self) -> float:
        with self._lock:
            return self._samples_seen / SAMPLE_RATE

    def _on_audio(
        self, indata: Samples, _frames: int, _time: object, _status: sd.CallbackFlags
    ) -> None:
        chunk = indata[:, 0].copy()
        with self._lock:
            self._samples_seen += len(chunk)
            if self._segmenter is None:
                self._chunks.append(chunk)
                return
            phrases = self._segmenter.feed(chunk)
        for phrase in phrases:
            if self._on_phrase is not None:
                self._on_phrase(phrase)
