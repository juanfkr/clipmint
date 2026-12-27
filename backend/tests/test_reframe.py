from dataclasses import replace
from pathlib import Path

import pytest

from clipmint.media import MediaInfo
from clipmint.models import Clip, Layout
from clipmint.pipeline.reframe import (
    Crop,
    Face,
    FaceSample,
    Framing,
    Shot,
    faces_are_prominent,
    find_camera,
    plan_crops,
    plan_framing,
    plan_shots,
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
    clip = Clip(index=1, start=0, end=30, title="t", score=1, chosen_layout=Layout.FACE)

    assert plan_framing(Path("unused.mp4"), info, clip).layout is Layout.FIT


def test_crop_expression_accumulates_scene_differences() -> None:
    framing = Framing((Shot(0, Layout.FACE, (Crop(0, 100), Crop(2, 400), Crop(5, 50))),), 608)

    graph = build_filter(framing)

    assert "'100+(300)*gte(t,1.9995)+(-350)*gte(t,4.9995)'" in graph


INFO = MediaInfo(duration=60, width=1920, height=1080, has_audio=True)
WEBCAM = Face(0.9, 0.2, 0.06, 0.14)
CLOSE_UP = Face(0.5, 0.4, 0.2, 0.5)


def scene(start: float, seconds: float, *faces: Face, flatness: float = 0.1) -> list[FaceSample]:
    center = next((f.x for f in faces if f.height >= 0.15), None)
    return [FaceSample(start + i / 3, center, faces, flatness) for i in range(round(seconds * 3))]


def layouts(samples: list[FaceSample], starts: list[float]) -> list[tuple[float, Layout]]:
    return [(shot.start, shot.layout) for shot in plan_shots(samples, starts, INFO)]


def test_each_scene_gets_the_layout_that_suits_it() -> None:
    samples = [*scene(0, 5, CLOSE_UP), *scene(5, 5, WEBCAM), *scene(10, 5), *scene(15, 5)]

    assert layouts(samples, [0, 5, 10, 15]) == [
        (0, Layout.FACE),
        (5, Layout.SPLIT),
        (10, Layout.FIT),  # Joined with the next scene.
    ]


def test_very_short_scene_keeps_the_previous_layout() -> None:
    samples = [*scene(0, 5, WEBCAM), *scene(5, 0.67), *scene(5.67, 5, WEBCAM)]

    assert layouts(samples, [0, 5, 5.67]) == [(0, Layout.SPLIT)]


def test_screens_with_text_are_shown_whole() -> None:
    assert layouts(scene(0, 5, WEBCAM, flatness=0.8), [0]) == [(0, Layout.FIT)]


@pytest.mark.parametrize("x", [0.1, 0.25, 0.75, 0.9])
def test_split_panels_fit_the_frame_and_show_the_webcam_once(x: float) -> None:
    [shot] = plan_shots(scene(0, 5, replace(WEBCAM, x=x)), [0], INFO)

    assert shot.camera is not None and shot.content is not None
    for box, ratio in ((shot.camera, 1080 / 768), (shot.content, 1080 / 1152)):
        assert 0 <= box.left <= 1920 - box.width
        assert 0 <= box.top <= 1080 - box.height
        assert box.width / box.height == pytest.approx(ratio, rel=0.02)
    assert not shot.content.left < x * 1920 < shot.content.left + shot.content.width


def test_only_a_fixed_lonely_face_at_a_side_is_a_webcam() -> None:
    moving = [FaceSample(i / 3, None, (replace(WEBCAM, x=0.75 + i * 0.02),)) for i in range(12)]

    assert find_camera(scene(0, 5, WEBCAM)) == WEBCAM
    assert find_camera(scene(0, 5, replace(WEBCAM, x=0.5))) is None
    assert find_camera(moving) is None
    assert find_camera(scene(0, 5, WEBCAM, replace(WEBCAM, x=0.1))) is None
    assert find_camera([*scene(0, 2, WEBCAM), *scene(2, 8)]) is None
    assert find_camera([*scene(0, 2, WEBCAM), *scene(2, 8)], chosen=True) == WEBCAM
