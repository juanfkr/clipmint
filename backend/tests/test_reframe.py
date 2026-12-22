from pathlib import Path

import pytest

from clipmint.media import MediaInfo
from clipmint.models import Clip, Layout, Method
from clipmint.pipeline.reframe import (
    Crop,
    FaceSample,
    Framing,
    faces_are_prominent,
    plan_crops,
    plan_framing,
)
from clipmint.pipeline.render import build_filter


def test_each_scene_gets_its_own_crop() -> None:
    samples = [FaceSample(0, 0.25), FaceSample(1, 0.26), FaceSample(5, 0.75), FaceSample(6, None)]

    crops = plan_crops(samples, [0, 4], width=1920, crop_width=608)

    assert [c.start for c in crops] == [0, 4]
    assert crops[0].left < 304 < crops[1].left


@pytest.mark.parametrize(("center", "left"), [(0.0, 0), (1.0, 1312)])
def test_crop_stays_inside_the_frame(center: float, left: int) -> None:
    crops = plan_crops([FaceSample(0, center)], [0], width=1920, crop_width=608)

    assert crops == [Crop(0, left)]


def test_scene_without_a_face_is_centered() -> None:
    assert plan_crops([], [0], width=1920, crop_width=608) == [Crop(0, 656)]


def test_two_people_never_produce_a_crop_between_them() -> None:
    samples = [FaceSample(0, 0.2), FaceSample(1, 0.8)]

    [crop] = plan_crops(samples, [0], width=1920, crop_width=608)

    assert crop.left in (80, 1232)


def test_crop_follows_a_face_that_moves_away_for_good() -> None:
    samples = [FaceSample(i / 3, 0.3 if i < 9 else 0.7) for i in range(18)]

    crops = plan_crops(samples, [0], width=1920, crop_width=608)

    assert [(c.start, c.left) for c in crops] == [(0, 272), (3, 1040)]


def test_crop_ignores_short_detection_errors() -> None:
    samples = [FaceSample(i / 3, 0.9 if i in (5, 6) else 0.3) for i in range(18)]

    assert len(plan_crops(samples, [0], width=1920, crop_width=608)) == 1


def test_rare_faces_are_not_prominent() -> None:
    assert not faces_are_prominent([])
    assert not faces_are_prominent([FaceSample(0, 0.5), FaceSample(1, None), FaceSample(2, None)])
    assert faces_are_prominent([FaceSample(0, 0.5), FaceSample(1, 0.5), FaceSample(2, None)])


def test_vertical_sources_always_use_fit() -> None:
    info = MediaInfo(duration=60, width=1080, height=1920, has_audio=True)
    clip = Clip(index=1, start=0, end=30, title="t", score=1, method=Method.SPEECH)

    framing = plan_framing(Path("unused.mp4"), info, clip, Layout.FACE)

    assert framing == Framing(Layout.FIT)


def test_crop_expression_accumulates_scene_differences() -> None:
    framing = Framing(Layout.FACE, 608, (Crop(0, 100), Crop(2, 400), Crop(5, 50)))

    graph = build_filter(framing)

    assert "'100+(300)*gte(t,1.9995)+(-350)*gte(t,4.9995)'" in graph
