import numpy as np

from clipmint.pipeline.audio_peaks import select_from_audio


def test_loud_moments_are_found_without_overlap() -> None:
    levels = np.full(900, -30.0)
    levels[200:215] = -8
    levels[600:620] = -5

    clips = select_from_audio(levels)

    assert clips[0].start <= 600 < 620 <= clips[0].end
    assert clips[0].score == 100
    assert any(c.start <= 200 < 215 <= c.end for c in clips)
    ordered = sorted(clips, key=lambda c: c.start)
    assert all(a.end <= b.start for a, b in zip(ordered, ordered[1:], strict=False))
    assert all(0 <= c.start < c.end <= 900 for c in clips)


def test_constant_loudness_still_gives_one_clip() -> None:
    clips = select_from_audio(np.full(120, -20.0))

    assert len(clips) == 1
    assert clips[0].score == 0
    assert "início" in clips[0].reason


def test_audio_shorter_than_a_clip_gives_nothing() -> None:
    assert select_from_audio(np.full(20, -20.0)) == []
