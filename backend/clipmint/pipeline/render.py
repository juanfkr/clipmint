"""Render vertical clips with ffmpeg."""

from collections.abc import Sequence
from pathlib import Path

from clipmint import config
from clipmint.media import ProgressCallback, run_ffmpeg
from clipmint.models import Clip, Layout
from clipmint.pipeline.reframe import Crop, Framing

_WIDTH, _HEIGHT = config.OUTPUT_WIDTH, config.OUTPUT_HEIGHT

# The background is blurred at a quarter of the size, which is far cheaper and
# looks the same once it is scaled up.
_FIT_FILTER = (
    "[0:v]split[back][front];"
    f"[back]scale={_WIDTH // 4}:{_HEIGHT // 4}:force_original_aspect_ratio=increase,"
    f"crop={_WIDTH // 4}:{_HEIGHT // 4},boxblur=8:2,scale={_WIDTH}:{_HEIGHT}[blurred];"
    f"[front]scale={_WIDTH}:{_HEIGHT}:force_original_aspect_ratio=decrease:"
    "force_divisible_by=2[whole];"
    "[blurred][whole]overlay=(W-w)/2:(H-h)/2,setsar=1,format=yuv420p[out]"
)


def render_clip(
    source: Path, clip: Clip, framing: Framing, output: Path, on_progress: ProgressCallback
) -> None:
    """Render one clip, replacing the output only after ffmpeg succeeds."""
    output.parent.mkdir(exist_ok=True)
    temporary = output.with_name(f".{output.stem}.tmp.mp4")
    arguments = ["-ss", f"{clip.start:.3f}", "-i", str(source), "-t", f"{clip.duration:.3f}"]
    arguments += ["-filter_complex", build_filter(framing), "-map", "[out]", "-map", "0:a:0"]
    arguments += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20"]
    arguments += ["-c:a", "aac", "-b:a", "160k", "-ac", "2", "-movflags", "+faststart"]
    try:
        run_ffmpeg([*arguments, str(temporary)], clip.duration, on_progress)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)


def build_filter(framing: Framing) -> str:
    """Build the ffmpeg filter graph for a layout."""
    if framing.layout is Layout.FIT:
        return _FIT_FILTER
    return (
        f"[0:v]crop={framing.crop_width}:ih:'{_crop_position(framing.crops)}':0,"
        f"scale={_WIDTH}:{_HEIGHT},setsar=1,format=yuv420p[out]"
    )


def _crop_position(crops: Sequence[Crop]) -> str:
    """Build an expression that jumps to the crop of each scene as time passes.

    It adds up the differences between scenes instead of nesting ``if`` calls,
    because ffmpeg limits how deep an expression can be nested.
    """
    terms = [str(crops[0].left)]
    for previous, current in zip(crops, crops[1:], strict=False):
        # Half a millisecond of slack absorbs rounding in frame timestamps.
        terms.append(f"({current.left - previous.left})*gte(t,{current.start - 0.0005:.4f})")
    return "+".join(terms)
