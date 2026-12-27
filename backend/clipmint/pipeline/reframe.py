"""Decide how each clip fits a vertical frame."""

import hashlib
import subprocess
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import httpx
import numpy as np
import numpy.typing as npt

from clipmint import config
from clipmint.errors import PipelineError
from clipmint.media import MediaInfo
from clipmint.models import Clip, Layout
from clipmint.storage import write_atomic

_SAMPLES_PER_SECOND = 3
_SAMPLE_WIDTH = 640
_SCENE_THRESHOLD = 10
_FACE_CONFIDENCE = 0.7
# A face must be this tall, relative to the frame, to be the subject of the video.
# Smaller ones are usually a webcam over a game or a speaker beside slides.
_MIN_FACE_HEIGHT = 0.15
# Share of samples that need such a face for the automatic choice of FACE.
_MIN_FACE_PRESENCE = 0.6
# The crop moves within a scene once the face has been this far from its center,
# relative to the crop width, for this many samples in a row (one second).
_MAX_DRIFT = 0.3
_DRIFT_SAMPLES = 3
# A webcam face stays within this distance, relative to the frame, for this share of
# the samples. It can be larger than a small face, but not as large as a close-up.
_CAMERA_DRIFT = 0.05
_MIN_CAMERA_SAMPLES = 3
# Scenes with fewer samples, about one second, keep the previous layout.
_MIN_LAYOUT_SAMPLES = 3
_MIN_CAMERA_PRESENCE = 0.5
_MIN_CHOSEN_CAMERA_PRESENCE = 0.15
_MAX_CAMERA_FACE_HEIGHT = 0.25
_MAX_COMPANY = 0.3
# Slides and screens have a plain background, unlike games. They hold text, which must
# not be cropped, so above this flatness the whole frame is shown.
_MAX_CONTENT_FLATNESS = 0.35


@dataclass(frozen=True)
class Face:
    """A detected face: center and size, relative to the frame."""

    x: float
    y: float
    width: float
    height: float

    @property
    def area(self) -> float:
        """Share of the frame covered by the face."""
        return self.width * self.height


@dataclass(frozen=True)
class FaceSample:
    """Faces found in one sampled frame."""

    time: float
    center: float | None
    """Horizontal center of the main face from 0 to 1, or None without a prominent one."""
    faces: tuple[Face, ...] = ()
    flatness: float = 0.0
    """Share of the frame with practically the same brightness."""


@dataclass(frozen=True)
class Crop:
    """Horizontal crop position used from a given time until the next crop."""

    start: float
    left: int


@dataclass(frozen=True)
class Box:
    """Area of the source frame, in pixels."""

    left: int
    top: int
    width: int
    height: int


@dataclass(frozen=True)
class Shot:
    """Consecutive scenes shown with the same layout."""

    start: float
    layout: Layout
    crops: tuple[Crop, ...] = ()
    """For FACE."""
    camera: Box | None = None
    """For SPLIT, the webcam."""
    content: Box | None = None
    """For SPLIT, what is shown below the webcam."""


@dataclass(frozen=True)
class Framing:
    """Everything the renderer needs to know about the layout of a clip."""

    shots: tuple[Shot, ...]
    crop_width: int = 0

    @property
    def layout(self) -> Layout:
        """The layout of the whole clip, or MIXED."""
        layouts = {shot.layout for shot in self.shots}
        return layouts.pop() if len(layouts) == 1 else Layout.MIXED


_WHOLE_FRAME = Framing((Shot(0.0, Layout.FIT),))


def plan_framing(source: Path, info: MediaInfo, clip: Clip) -> Framing:
    """Choose how each scene of a clip is shown, or apply the layout the user chose.

    Raises:
        PipelineError: If the user chose SPLIT and the clip has no webcam.
    """
    crop_width = _crop_width(info)
    if clip.chosen_layout is Layout.FIT or crop_width >= info.width:
        return _WHOLE_FRAME

    samples = sample_faces(source, info, clip)
    if clip.chosen_layout is Layout.SPLIT:
        camera = find_camera(samples, chosen=True)
        if camera is None:
            raise PipelineError("Nenhuma webcam fixa foi encontrada neste clip.")
        return Framing((_split_shot(0.0, camera, info),))
    scenes = _scene_starts(source, clip)
    if clip.chosen_layout is Layout.FACE:
        crops = plan_crops(samples, scenes, info.width, crop_width)
        return Framing((Shot(0.0, Layout.FACE, tuple(crops)),), crop_width)
    return Framing(tuple(plan_shots(samples, scenes, info)), crop_width)


def plan_shots(
    samples: Sequence[FaceSample], scene_starts: Sequence[float], info: MediaInfo
) -> list[Shot]:
    """Pick the layout of each scene and join neighbours that share it."""
    shots: list[Shot] = []
    camera: Face | None = None
    crop_width = _crop_width(info)
    for index, start in enumerate(scene_starts):
        end = scene_starts[index + 1] if index + 1 < len(scene_starts) else float("inf")
        inside = [sample for sample in samples if start <= sample.time < end]
        previous = shots[-1] if shots else None
        found = find_camera(inside)
        if previous and len(inside) < _MIN_LAYOUT_SAMPLES:
            layout = previous.layout  # A flash is too short for a change of layout.
        elif found:
            flatness = _median([sample.flatness for sample in inside])
            layout = Layout.SPLIT if flatness <= _MAX_CONTENT_FLATNESS else Layout.FIT
        else:
            layout = Layout.FACE if faces_are_prominent(inside) else Layout.FIT

        crops: tuple[Crop, ...] = ()
        if layout is Layout.FACE:
            crops = tuple(plan_crops(inside, [start], info.width, crop_width))
        same_camera = (
            layout is not Layout.SPLIT
            or found is None
            or (camera is not None and _is_near(found, camera))
        )
        if previous and previous.layout is layout and same_camera:
            shots[-1] = replace(previous, crops=previous.crops + crops)
        elif layout is Layout.SPLIT and found:
            camera = found
            shots.append(_split_shot(start, found, info))
        else:
            shots.append(Shot(start, layout, crops))
    return shots


def find_camera(samples: Sequence[FaceSample], *, chosen: bool = False) -> Face | None:
    """Find a webcam shown over the content: a small face fixed near a side.

    Args:
        samples: Faces of a scene, or of the whole clip.
        chosen: Whether the user said that there is one, so less evidence is enough.
    """
    candidates = [
        (number, face)
        for number, sample in enumerate(samples)
        for face in sample.faces
        if _may_be_camera(face)
    ]
    if not candidates:
        return None

    def around(anchor: Face) -> dict[int, Face]:
        return {n: f for n, f in candidates if _is_near(f, anchor)}

    found = max((around(face) for _, face in candidates), key=len)
    presence = _MIN_CHOSEN_CAMERA_PRESENCE if chosen else _MIN_CAMERA_PRESENCE
    if len(found) < max(_MIN_CAMERA_SAMPLES, presence * len(samples)):
        return None
    faces = list(found.values())
    camera = Face(
        _median([f.x for f in faces]),
        _median([f.y for f in faces]),
        _median([f.width for f in faces]),
        _median([f.height for f in faces]),
    )
    # Several people of similar size are a conversation, not a webcam.
    company = sum(
        any(f.area >= camera.area / 2 and not _is_near(f, camera) for f in sample.faces)
        for sample in samples
    )
    if not chosen and company > _MAX_COMPANY * len(samples):
        return None
    return camera


def _may_be_camera(face: Face) -> bool:
    if face.height < _MIN_FACE_HEIGHT:
        return not 0.3 <= face.x <= 0.7
    # Larger faces are usually the subject, unless they are in a corner.
    in_corner = not 0.2 <= face.x <= 0.8 and not 0.3 <= face.y <= 0.65
    return in_corner and face.height <= _MAX_CAMERA_FACE_HEIGHT


def _is_near(a: Face, b: Face) -> bool:
    return abs(a.x - b.x) <= _CAMERA_DRIFT and abs(a.y - b.y) <= _CAMERA_DRIFT


def _split_shot(start: float, camera: Face, info: MediaInfo) -> Shot:
    """Place the webcam above the content, both without distortion."""
    panel = config.CAMERA_PANEL_HEIGHT
    # The borders of the webcam are unknown, but a face usually fills half its height.
    top_height = min(info.height, 2.2 * camera.height * info.height)
    top_ratio = config.OUTPUT_WIDTH / panel
    top = _box(camera.x, camera.y + 0.1 * camera.height, top_height, top_ratio, info)

    ratio = config.OUTPUT_WIDTH / (config.OUTPUT_HEIGHT - panel)
    width = min(1.0, info.height * ratio / info.width)
    # The content stays centered unless that would show the webcam twice.
    margin = max(1.2 * camera.width, 1.4 * camera.height * info.height / info.width)
    if camera.x < 0.5:
        x = min(max(0.5, camera.x + margin + width / 2), 1 - width / 2)
    else:
        x = max(min(0.5, camera.x - margin - width / 2), width / 2)
    return Shot(start, Layout.SPLIT, camera=top, content=_box(x, 0.5, info.height, ratio, info))


def _box(x: float, y: float, height: float, ratio: float, info: MediaInfo) -> Box:
    """Build a box around a point, with even numbers and inside the frame."""
    height = min(height, info.width / ratio)
    even_width, even_height = (max(2, int(v / 2) * 2) for v in (height * ratio, height))
    left = max(0.0, min(info.width - even_width, x * info.width - even_width / 2))
    top = max(0.0, min(info.height - even_height, y * info.height - even_height / 2))
    return Box(int(left / 2) * 2, int(top / 2) * 2, even_width, even_height)


def faces_are_prominent(samples: Sequence[FaceSample]) -> bool:
    """Tell whether a large face is visible in most of the samples."""
    if not samples:
        return False
    found = sum(sample.center is not None for sample in samples)
    return found / len(samples) >= _MIN_FACE_PRESENCE


def plan_crops(
    samples: Sequence[FaceSample], scene_starts: Sequence[float], width: int, crop_width: int
) -> list[Crop]:
    """Give each scene a fixed crop around its face, or the center without one.

    A scene gets more than one crop only when the face moves away for good, because
    the person walked or the camera panned.
    """
    crops: list[Crop] = []
    max_drift = _MAX_DRIFT * crop_width / width
    for index, start in enumerate(scene_starts):
        end = scene_starts[index + 1] if index + 1 < len(scene_starts) else float("inf")
        visible = [
            (s.time, s.center) for s in samples if start <= s.time < end and s.center is not None
        ]
        for number, group in enumerate(_split_by_position(visible, max_drift)):
            left = round(_median([center for _, center in group]) * width - crop_width / 2)
            crop_start = start if number == 0 else group[0][0]
            crops.append(Crop(crop_start, max(0, min(width - crop_width, left))))
        if not visible:
            crops.append(Crop(start, (width - crop_width) // 2))
    return crops


def _split_by_position(
    faces: Sequence[tuple[float, float]], max_drift: float
) -> list[list[tuple[float, float]]]:
    """Group consecutive (time, center) pairs that a single crop can hold.

    Short deviations stay in the group: they are detection errors or quick gestures.
    """
    groups: list[list[tuple[float, float]]] = []
    current: list[tuple[float, float]] = []
    away: list[tuple[float, float]] = []
    for face in faces:
        if not current or abs(face[1] - _median([c for _, c in current])) <= max_drift:
            current += [*away, face]
            away = []
            continue
        away.append(face)
        if len(away) == _DRIFT_SAMPLES:
            groups.append(current)
            current, away = away, []
    if current:
        groups.append(current + away)
    return groups


def _median(values: Sequence[float]) -> float:
    """Return the middle value.

    Always an actual value, never an average: the midpoint of two people shows neither.
    """
    return sorted(values)[len(values) // 2]


def sample_faces(source: Path, info: MediaInfo, clip: Clip) -> list[FaceSample]:
    """Find the faces in a few frames per second of the clip."""
    height = max(2, round(_SAMPLE_WIDTH * info.height / info.width / 2) * 2)
    detector = cv2.FaceDetectorYN.create(
        str(_face_model()), "", (_SAMPLE_WIDTH, height), _FACE_CONFIDENCE
    )
    samples: list[FaceSample] = []
    for number, frame in enumerate(_read_frames(source, clip, height)):
        _, faces = detector.detect(frame)
        # Each row starts with x, y, width and height, in pixels.
        found = (
            tuple(
                Face(
                    (x + face_width / 2) / _SAMPLE_WIDTH,
                    (y + face_height / 2) / height,
                    face_width / _SAMPLE_WIDTH,
                    face_height / height,
                )
                for x, y, face_width, face_height in (map(float, row[:4]) for row in faces)
            )
            if faces is not None
            else ()
        )
        main = max(found, key=lambda face: face.area, default=None)
        center = main.x if main and main.height >= _MIN_FACE_HEIGHT else None
        samples.append(FaceSample(number / _SAMPLES_PER_SECOND, center, found, _flatness(frame)))
    return samples


def _flatness(frame: npt.NDArray[np.uint8]) -> float:
    """Return the largest share of pixels within a narrow range of brightness."""
    histogram = np.bincount(frame.mean(axis=2).astype(np.uint8).ravel(), minlength=256)
    return float(np.convolve(histogram, np.ones(9), mode="same").max() / histogram.sum())


def _crop_width(info: MediaInfo) -> int:
    """Return the even width of a full-height crop with the output proportions."""
    return round(info.height * config.OUTPUT_WIDTH / config.OUTPUT_HEIGHT / 2) * 2


def _read_frames(source: Path, clip: Clip, height: int) -> Iterator[npt.NDArray[np.uint8]]:
    """Yield small BGR frames of the clip at a low, constant rate."""
    command = ["ffmpeg", "-nostdin", "-v", "error", "-ss", f"{clip.start:.3f}", "-i", str(source)]
    command += ["-t", f"{clip.duration:.3f}", "-an"]
    command += ["-vf", f"fps={_SAMPLES_PER_SECOND},scale={_SAMPLE_WIDTH}:{height}"]
    command += ["-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"]
    size = _SAMPLE_WIDTH * height * 3
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as process:
        assert process.stdout is not None
        while len(data := process.stdout.read(size)) == size:
            yield np.frombuffer(data, dtype=np.uint8).reshape(height, _SAMPLE_WIDTH, 3)
    if process.returncode != 0:
        raise PipelineError("Não foi possível ler os quadros do vídeo.")


def _scene_starts(source: Path, clip: Clip) -> list[float]:
    """Return when each scene begins, relative to the clip; the first is always 0."""
    filters = (
        f"scale=320:-2,scdet=threshold={_SCENE_THRESHOLD},"
        "metadata=mode=print:key=lavfi.scd.time:file=-"
    )
    command = ["ffmpeg", "-nostdin", "-v", "error", "-ss", f"{clip.start:.3f}", "-i", str(source)]
    command += ["-t", f"{clip.duration:.3f}", "-an", "-vf", filters, "-f", "null", "-"]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise PipelineError("Não foi possível detectar as cenas do vídeo.")
    prefix = "lavfi.scd.time="
    times = [
        float(line.removeprefix(prefix))
        for line in result.stdout.splitlines()
        if line.startswith(prefix)
    ]
    return [0.0, *(time for time in times if time > 0)]


def _face_model() -> Path:
    """Return the face detection model, downloading it on first use."""
    path = config.MODELS_DIR / config.FACE_MODEL_URL.rsplit("/", 1)[-1]
    if path.exists():
        return path
    try:
        response = httpx.get(config.FACE_MODEL_URL, follow_redirects=True, timeout=60)
        response.raise_for_status()
    except httpx.HTTPError as error:
        raise PipelineError("Não foi possível baixar o detector de rostos.") from error
    if hashlib.sha256(response.content).hexdigest() != config.FACE_MODEL_SHA256:
        raise PipelineError("O detector de rostos baixado está corrompido.")
    path.parent.mkdir(parents=True, exist_ok=True)
    write_atomic(path, response.content)
    return path
