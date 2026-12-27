import wave
from pathlib import Path

import numpy as np
import pytest

from clipmint.models import Clip
from clipmint.pipeline.pauses import plan_kept


def write_audio(path: Path, pauses: list[tuple[float, float]], seconds: int, noise: float) -> None:
    """Write a tone that drops to the noise level during the pauses."""
    time = np.arange(seconds * 16000) / 16000
    volume = np.full(len(time), 0.3)
    for start, end in pauses:
        volume[(time >= start) & (time < end)] = noise
    samples = (volume * np.sin(2 * np.pi * 440 * time) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(16000)
        file.writeframes(samples.tobytes())


def plan(path: Path, start: float, end: float) -> list[tuple[float, float]]:
    clip = Clip(index=1, start=start, end=end, title="t", score=1)
    return [(round(p.start, 2), round(p.end, 2)) for p in plan_kept(path, clip)]


def test_long_pauses_are_shortened_and_short_ones_stay(tmp_path: Path) -> None:
    audio = tmp_path / "audio.wav"
    write_audio(audio, [(12, 14), (30, 30.4)], seconds=60, noise=0.001)

    assert plan(audio, 10, 50) == [(0, 2.15), (3.85, 40)]  # Part of the pause remains.


@pytest.mark.parametrize("noise", [0.1, 0.3])
def test_nothing_is_cut_with_sound_in_the_background(tmp_path: Path, noise: float) -> None:
    audio = tmp_path / "audio.wav"
    write_audio(audio, [(12, 14)], seconds=60, noise=noise)

    assert plan(audio, 10, 50) == []


def test_clip_never_becomes_shorter_than_the_minimum(tmp_path: Path) -> None:
    audio = tmp_path / "audio.wav"
    write_audio(audio, [(5, 6), (10, 13)], seconds=60, noise=0.001)

    # Only 3 seconds can go: the long pause fits and then the short one does not.
    assert plan(audio, 0, 33) == [(0, 10.15), (12.85, 33)]


def test_mostly_silent_clip_is_left_alone(tmp_path: Path) -> None:
    audio = tmp_path / "audio.wav"
    write_audio(audio, [(5, 30)], seconds=60, noise=0.001)

    assert plan(audio, 0, 50) == []
