"""Speech to text with MLX Whisper, on the Mac's GPU. Nothing leaves the machine.

API: https://github.com/ml-explore/mlx-examples/tree/main/whisper
"""

from __future__ import annotations

import os
import sys
import wave
from pathlib import Path

import numpy as np

from murmur.audio import SAMPLE_RATE, Samples
from murmur.config import Config


def resolve_model(model: str) -> str:
    """A local folder for `model`, downloading it only if it is not cached yet.

    Passing the folder (not the repo name) to MLX Whisper keeps every later
    start fully offline: no call to Hugging Face to check for updates.
    """
    if Path(model).expanduser().is_dir():
        return str(Path(model).expanduser())
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        return snapshot_download(model, local_files_only=True)
    except LocalEntryNotFoundError:
        print(f"[murmur] downloading {model} (first run only)", file=sys.stderr)
        return snapshot_download(model)


class Transcriber:
    def __init__(self, config: Config) -> None:
        self._model = config.model
        self._path: str | None = None
        self._language = config.language or None
        vocabulary = ", ".join(config.vocabulary)
        self._prompt = f"Glossary: {vocabulary}." if vocabulary else None

    def warm_up(self) -> None:
        """Download (first run) and load the model so the first dictation is fast."""
        self.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32))

    def transcribe(self, samples: Samples) -> str:
        # Imported here: it pulls in MLX and takes seconds, and tests of the
        # rest of the app should not pay for it.
        import mlx_whisper

        if self._path is None:
            self._path = resolve_model(self._model)
        result = mlx_whisper.transcribe(
            samples,
            path_or_hf_repo=self._path,
            language=self._language,
            initial_prompt=self._prompt,
            # Each dictation stands alone; carrying text over lets one bad
            # segment repeat itself through the rest.
            condition_on_previous_text=False,
            verbose=None,
        )
        return str(result["text"]).strip()


def read_wav(path: Path) -> Samples:
    """Load a 16-bit PCM WAV as 16 kHz mono float32."""
    with wave.open(str(path), "rb") as wav:
        if wav.getsampwidth() != 2:
            raise ValueError(f"{path.name}: only 16-bit PCM WAV is supported")
        rate, channels = wav.getframerate(), wav.getnchannels()
        pcm = np.frombuffer(wav.readframes(wav.getnframes()), dtype=np.int16)
    samples = pcm.reshape(-1, channels).mean(axis=1).astype(np.float32) / 32768.0
    if rate != SAMPLE_RATE:
        target = np.linspace(0, len(samples) - 1, int(len(samples) * SAMPLE_RATE / rate))
        samples = np.interp(target, np.arange(len(samples)), samples).astype(np.float32)
    return samples
