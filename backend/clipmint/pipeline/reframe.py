"""Decide how each clip fits a vertical frame."""

import hashlib
import subprocess
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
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


@dataclass(frozen=True)
class FaceSample:
    """Main face found in one sampled frame."""

    time: float
    center: float | None
    """Horizontal center from 0 to 1, or None without a prominent face."""


@dataclass(frozen=True)
class Crop:
    """Horizontal crop position used from a given time until the next crop."""

    start: float
    left: int


@dataclass(frozen=True)
class Framing:
    """Everything the renderer needs to know about the layout of a clip."""

    layout: Layout
    crop_width: int = 0
    crops: tuple[Crop, ...] = ()


def plan_framing(
    source: Path, info: MediaInfo, clip: Clip, requested: Layout | None = None
) -> Framing:
    """Choose the layout of a clip and, for FACE, where to crop each scene.

    Args:
        source: Original video.
        info: Properties of the original video.
        clip: Excerpt to analyse.
        requested: Layout chosen by the user; None selects it automatically.
    """
    crop_width = _crop_width(info)
    if requested is Layout.FIT or crop_width >= info.width:
        return Framing(Layout.FIT)

    samples = sample_faces(source, info, clip)
    if requested is None and not faces_are_prominent(samples):
        return Framing(Layout.FIT)
    crops = plan_crops(samples, _scene_starts(source, clip), info.width, crop_width)
    return Framing(Layout.FACE, crop_width, tuple(crops))


def faces_are_prominent(samples: Sequence[FaceSample]) -> bool:
    """Tell whether a large face is visible during most of the clip."""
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
    """Find the main face in a few frames per second of the clip."""
    height = max(2, round(_SAMPLE_WIDTH * info.height / info.width / 2) * 2)
    detector = cv2.FaceDetectorYN.create(
        str(_face_model()), "", (_SAMPLE_WIDTH, height), _FACE_CONFIDENCE
    )
    samples: list[FaceSample] = []
    for number, frame in enumerate(_read_frames(source, clip, height)):
        _, faces = detector.detect(frame)
        center: float | None = None
        if faces is not None:
            # Each row starts with x, y, width and height, in pixels.
            x, _, face_width, face_height = max(faces, key=lambda f: float(f[2] * f[3]))[:4]
            if face_height / height >= _MIN_FACE_HEIGHT:
                center = float((x + face_width / 2) / _SAMPLE_WIDTH)
        samples.append(FaceSample(number / _SAMPLES_PER_SECOND, center))
    return samples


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
