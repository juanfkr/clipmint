"""Thin wrappers around the ffmpeg and ffprobe command-line tools."""

import json
import subprocess
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from clipmint.errors import PipelineError

type ProgressCallback = Callable[[float], None]


@dataclass(frozen=True)
class MediaInfo:
    """Properties of a video file that the pipeline depends on."""

    duration: float
    width: int
    height: int
    has_audio: bool


def ignore_progress(_: float) -> None:
    """Discard progress updates."""


def probe(path: Path) -> MediaInfo:
    """Read the properties of a video file.

    Width and height are the displayed ones, after applying rotation metadata.

    Raises:
        PipelineError: If the file is not a readable video.
    """
    command = ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise PipelineError("O arquivo não é um vídeo válido.")
    data: dict[str, Any] = json.loads(result.stdout)
    streams: list[dict[str, Any]] = data.get("streams", [])
    video = next(
        (
            s
            for s in streams
            if s["codec_type"] == "video" and not s.get("disposition", {}).get("attached_pic")
        ),
        None,
    )
    duration = data.get("format", {}).get("duration")
    if video is None or duration is None:
        raise PipelineError("O arquivo não contém vídeo.")

    width, height = int(video["width"]), int(video["height"])
    rotations = [int(d["rotation"]) for d in video.get("side_data_list", []) if "rotation" in d]
    if rotations and rotations[0] % 180 != 0:
        width, height = height, width
    return MediaInfo(
        duration=float(duration),
        width=width,
        height=height,
        has_audio=any(s["codec_type"] == "audio" for s in streams),
    )


def run_ffmpeg(
    arguments: list[str], duration: float, on_progress: ProgressCallback = ignore_progress
) -> None:
    """Run ffmpeg, reporting progress as a fraction of the output duration.

    Raises:
        PipelineError: If ffmpeg exits with an error.
    """
    command = ["ffmpeg", "-y", "-nostdin", "-v", "error", "-progress", "pipe:1", *arguments]
    # Errors share the progress pipe, so neither stream can fill up and block.
    process = subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace"
    )
    assert process.stdout is not None
    last_lines: deque[str] = deque(maxlen=20)
    with process:
        for line in process.stdout:
            key, _, value = line.strip().partition("=")
            if key == "out_time_us" and value.lstrip("-").isdigit():
                on_progress(min(1.0, max(0.0, int(value) / 1_000_000 / duration)))
            else:
                last_lines.append(line.strip())
    if process.returncode != 0:
        raise PipelineError("Falha no ffmpeg: " + " | ".join(last_lines))
