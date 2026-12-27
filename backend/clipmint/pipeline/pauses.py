"""Find the pauses that can be cut from a clip.

Only silence measured in the audio is cut. Word times are too rough for that, and
Whisper already leaves most hesitations out of the transcript.
"""

import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt

from clipmint import config
from clipmint.models import Clip

_FRAME_SECONDS = 0.02
# Silence is relative to the speech of the clip, since recordings differ in volume.
_SILENCE_BELOW_SPEECH_DB = 25.0
_MIN_PAUSE_SECONDS = 0.6
# What remains of a pause on each side, so that speech keeps its rhythm.
_PADDING_SECONDS = 0.15
# Cutting more than this means the silence is part of the video.
_MAX_CUT_SHARE = 0.4

type Levels = npt.NDArray[np.float64]


@dataclass(frozen=True)
class Part:
    """Stretch of a clip that is kept, in seconds from the start of the clip."""

    start: float
    end: float

    @property
    def duration(self) -> float:
        """Length in seconds."""
        return self.end - self.start


def plan_kept(audio: Path, clip: Clip) -> list[Part]:
    """Return the parts to keep, or an empty list if there is nothing to cut."""
    cuts = find_cuts(_read_levels(audio, clip))
    # The clip must not become shorter than the minimum, so the longest pauses go first.
    minimum = config.MIN_CLIP_SECONDS if clip.duration >= config.MIN_CLIP_SECONDS else 0.0
    spare = clip.duration - minimum
    if sum(cut.duration for cut in cuts) > _MAX_CUT_SHARE * clip.duration:
        return []
    chosen: list[Part] = []
    for cut in sorted(cuts, key=lambda c: c.duration, reverse=True):
        if cut.duration <= spare:
            chosen.append(cut)
            spare -= cut.duration
    return _invert(sorted(chosen, key=lambda c: c.start), clip.duration)


def find_cuts(levels: Levels) -> list[Part]:
    """Find what to remove, given the loudness in dBFS of each frame of 20 ms."""
    if not len(levels):
        return []
    silent = levels < np.percentile(levels, 90) - _SILENCE_BELOW_SPEECH_DB
    changes = np.flatnonzero(np.diff(np.concatenate([[False], silent, [False]])))
    pauses = [
        (float(start) * _FRAME_SECONDS, float(end) * _FRAME_SECONDS)
        for start, end in zip(changes[::2], changes[1::2], strict=True)
    ]
    return [
        Part(start + _PADDING_SECONDS, end - _PADDING_SECONDS)
        for start, end in pauses
        if end - start >= _MIN_PAUSE_SECONDS
    ]


def _invert(cuts: list[Part], duration: float) -> list[Part]:
    """Turn the parts to remove into the parts to keep."""
    if not cuts:
        return []
    starts = [0.0, *(cut.end for cut in cuts)]
    ends = [*(cut.start for cut in cuts), duration]
    return [Part(start, end) for start, end in zip(starts, ends, strict=True) if end > start]


def _read_levels(audio: Path, clip: Clip) -> Levels:
    """Measure the loudness of a clip in the 16-bit mono WAV of its video."""
    with wave.open(str(audio)) as file:
        rate = file.getframerate()
        file.setpos(min(file.getnframes(), int(clip.start * rate)))
        pcm = np.frombuffer(file.readframes(int(clip.duration * rate)), dtype=np.int16)
    size = int(rate * _FRAME_SECONDS)
    frames = pcm[: len(pcm) // size * size].reshape(-1, size).astype(np.float64) / 32768
    levels: Levels = 20 * np.log10(np.sqrt(np.mean(frames**2, axis=1)) + 1e-5)
    return levels
