import wave
from pathlib import Path

import numpy as np

from murmur.audio import SAMPLE_RATE, Segmenter, has_speech
from murmur.transcribe import read_wav


def _tone(seconds: float, rate: int = SAMPLE_RATE, level: float = 0.2) -> np.ndarray:
    t = np.arange(int(seconds * rate)) / rate
    return (np.sin(2 * np.pi * 440 * t) * level).astype(np.float32)


def test_silence_and_blips_are_not_speech() -> None:
    assert not has_speech(np.zeros(SAMPLE_RATE, dtype=np.float32))
    assert not has_speech(_tone(0.1))
    assert not has_speech(np.zeros(0, dtype=np.float32))
    assert has_speech(_tone(1.0))


def test_read_wav_downmixes_and_resamples(tmp_path: Path) -> None:
    path = tmp_path / "stereo.wav"
    mono = (_tone(1.0, rate=44_100) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(2)
        wav.setsampwidth(2)
        wav.setframerate(44_100)
        wav.writeframes(np.column_stack([mono, mono]).tobytes())
    samples = read_wav(path)
    assert samples.dtype == np.float32
    assert abs(len(samples) - SAMPLE_RATE) <= 1
    assert 0.19 < float(np.abs(samples).max()) < 0.21


def _silence(seconds: float) -> np.ndarray:
    return np.zeros(int(seconds * SAMPLE_RATE), dtype=np.float32)


def _stream(segmenter: Segmenter, audio: np.ndarray, chunk: int = 512) -> list[np.ndarray]:
    phrases: list[np.ndarray] = []
    for start in range(0, len(audio), chunk):
        phrases.extend(segmenter.feed(audio[start : start + chunk]))
    return phrases


def test_phrases_are_cut_at_pauses_and_the_rest_is_flushed() -> None:
    segmenter = Segmenter(pause_seconds=0.8)
    audio = np.concatenate(
        [_silence(2.0), _tone(1.5), _silence(1.2), _tone(2.0), _silence(1.0), _tone(1.0)]
    )
    phrases = _stream(segmenter, audio)
    assert [round(len(p) / SAMPLE_RATE, 1) for p in phrases] == [2.1, 2.6]
    assert all(has_speech(p) for p in phrases)
    # the third phrase has had no pause after it yet: it comes out on flush
    rest = segmenter.flush()
    assert has_speech(rest) and 1.0 <= len(rest) / SAMPLE_RATE < 1.8
    assert len(segmenter.flush()) == 0


def test_no_voiced_audio_is_lost_or_repeated() -> None:
    segmenter = Segmenter(pause_seconds=0.8)
    audio = np.concatenate([_tone(1.0), _silence(1.0), _tone(1.0), _silence(1.0), _tone(0.7)])
    pieces = [*_stream(segmenter, audio, chunk=333), segmenter.flush()]
    loud = lambda x: int(np.sum(np.abs(x) > 0.01))  # noqa: E731
    assert sum(loud(p) for p in pieces) == loud(audio)


def test_a_short_pause_does_not_split_a_phrase() -> None:
    segmenter = Segmenter(pause_seconds=0.8)
    audio = np.concatenate([_tone(1.0), _silence(0.4), _tone(1.0)])
    assert _stream(segmenter, audio) == []
    assert round(len(segmenter.flush()) / SAMPLE_RATE, 1) == 2.4


def test_silence_and_clicks_produce_nothing_and_do_not_pile_up() -> None:
    segmenter = Segmenter(pause_seconds=0.8)
    audio = np.concatenate([_silence(20.0), _tone(0.09), _silence(5.0)])
    assert _stream(segmenter, audio) == []
    assert len(segmenter.flush()) / SAMPLE_RATE < 0.5


def test_speech_without_a_pause_is_cut_at_its_quietest_moment() -> None:
    segmenter = Segmenter(pause_seconds=0.8, max_seconds=6.0)
    # a short dip (too brief to count as a pause) 4.5 s in
    audio = np.concatenate([_tone(4.5), _tone(0.2, level=0.01), _tone(3.0)])
    phrases = _stream(segmenter, audio)
    assert len(phrases) == 1
    assert 4.4 < len(phrases[0]) / SAMPLE_RATE < 4.8
