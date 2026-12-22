"""Clip selection from loudness alone, for videos with little speech."""

import wave
from pathlib import Path

import numpy as np
import numpy.typing as npt

from clipmint import config
from clipmint.models import Clip, Method

_CLIP_SECONDS = 45
_BASELINE_SECONDS = 300
# How much of the best total a nearby start may lose in exchange for a cleaner cut.
_PEAK_TOLERANCE = 0.98
_SILENCE_DB = -80.0

type Levels = npt.NDArray[np.float64]


def read_levels(audio: Path) -> Levels:
    """Return the loudness of each second of a 16-bit mono WAV file, in dBFS."""
    levels: list[float] = []
    with wave.open(str(audio)) as file:
        rate = file.getframerate()
        while data := file.readframes(rate):
            samples = np.frombuffer(data, dtype=np.int16).astype(np.float64) / 32768
            rms = float(np.sqrt(np.mean(samples**2)))
            levels.append(20 * np.log10(rms) if rms > 0 else _SILENCE_DB)
    return np.clip(np.array(levels, dtype=np.float64), _SILENCE_DB, None)


def select_from_audio(levels: Levels, max_clips: int = config.MAX_CLIPS) -> list[Clip]:
    """Choose the excerpts that rise most above the usual loudness around them.

    Comparing with a local baseline finds reactions and climaxes, instead of simply
    picking a part of the video that is loud all the time.
    """
    length = min(_CLIP_SECONDS, len(levels))
    if length < config.MIN_CLIP_SECONDS:
        return []
    excitement = np.maximum(levels - _baseline(levels), 0)
    totals = np.convolve(excitement, np.ones(length), mode="valid")
    best = float(totals.max())

    chosen: list[tuple[int, int, float]] = []
    available = totals.copy()
    while len(chosen) < max_clips and available.max() > 0:
        peak = int(available.argmax())
        start = _cleanest_start(levels, totals, peak)
        end = start + length
        if all(end <= other_start or start >= other_end for other_start, other_end, _ in chosen):
            chosen.append((start, end, float(totals[peak])))
        available[max(0, peak - length + 1) : peak + length] = 0

    if not chosen:  # Constant loudness: nothing stands out, so use the beginning.
        chosen = [(0, length, 0.0)]
    return [
        Clip(
            index=index,
            start=start,
            end=end,
            title=f"Momento em {start // 60:02d}:{start % 60:02d}",
            reason=(
                "Trecho com volume acima do normal."
                if best
                else "Nada se destacou no áudio, então este é o início do vídeo."
            ),
            score=round(100 * total / best) if best else 0,
            method=Method.AUDIO,
        )
        for index, (start, end, total) in enumerate(chosen, start=1)
    ]


def _baseline(levels: Levels) -> Levels:
    """Return the median loudness of the minutes around each second."""
    half = _BASELINE_SECONDS // 2
    return np.array(
        [np.median(levels[max(0, i - half) : i + half + 1]) for i in range(len(levels))]
    )


def _cleanest_start(levels: Levels, totals: Levels, peak: int) -> int:
    """Return the quietest start that still contains the whole loud moment.

    Neighbouring starts whose total is practically the same are equivalent. Among
    them, a quiet second hides the cut, and the middle leaves room around the peak.
    """
    enough = totals >= totals[peak] * _PEAK_TOLERANCE
    first = last = peak
    while first > 0 and enough[first - 1]:
        first -= 1
    while last + 1 < len(totals) and enough[last + 1]:
        last += 1
    middle = (first + last) / 2
    return min(range(first, last + 1), key=lambda i: (round(float(levels[i])), abs(i - middle)))
