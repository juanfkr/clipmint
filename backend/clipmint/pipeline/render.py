"""Render vertical clips with ffmpeg."""

from collections.abc import Sequence
from pathlib import Path

from clipmint import config
from clipmint.media import ProgressCallback, run_ffmpeg
from clipmint.models import Clip, Layout
from clipmint.pipeline.pauses import Part
from clipmint.pipeline.reframe import Box, Crop, Framing, Shot

_WIDTH, _HEIGHT = config.OUTPUT_WIDTH, config.OUTPUT_HEIGHT
_PANEL = config.CAMERA_PANEL_HEIGHT
# Half a millisecond of slack absorbs rounding in frame timestamps.
_SLACK = 0.0005


def render_clip(
    source: Path,
    clip: Clip,
    framing: Framing,
    kept: Sequence[Part],
    output: Path,
    on_progress: ProgressCallback,
) -> None:
    """Render one clip, replacing the output only after ffmpeg succeeds.

    ``kept`` lists the parts that remain after cutting pauses; empty keeps everything.
    """
    output.parent.mkdir(exist_ok=True)
    temporary = output.with_name(f".{output.stem}.tmp.mp4")
    # Limiting the input, not the output, stops the reading there even with cuts.
    arguments = ["-ss", f"{clip.start:.3f}", "-t", f"{clip.duration:.3f}", "-i", str(source)]
    arguments += ["-filter_complex", build_filter(framing, kept)]
    arguments += ["-map", "[out]", "-map", "[sound]" if kept else "0:a:0"]
    arguments += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20"]
    arguments += ["-c:a", "aac", "-b:a", "160k", "-ac", "2", "-movflags", "+faststart"]
    length = sum(part.duration for part in kept) or clip.duration
    try:
        run_ffmpeg([*arguments, str(temporary)], length, on_progress)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)


def build_filter(framing: Framing, kept: Sequence[Part] = ()) -> str:
    """Build the ffmpeg filter graph of a clip."""
    framed = "[framed]" if kept else "[out]"
    shots = framing.shots
    if len(shots) == 1:
        graph = _shot_filter(shots[0], framing.crop_width, "[0:v]", framed, "s0")
    else:
        inputs = [f"[in{i}]" for i in range(len(shots))]
        chains = [f"[0:v]split={len(shots)}{''.join(inputs)}"]
        for i, shot in enumerate(shots):
            trim = f"trim=start={max(0.0, shot.start - _SLACK):.4f}"
            if i + 1 < len(shots):
                trim += f":end={shots[i + 1].start - _SLACK:.4f}"
            chains.append(f"{inputs[i]}{trim}[cut{i}]")
            chains.append(
                _shot_filter(shot, framing.crop_width, f"[cut{i}]", f"[shown{i}]", f"s{i}")
            )
            # The clock is reset only now, because crops use the time of the clip.
            chains.append(f"[shown{i}]setpts=PTS-STARTPTS[part{i}]")
        parts = "".join(f"[part{i}]" for i in range(len(shots)))
        graph = ";".join([*chains, f"{parts}concat=n={len(shots)}{framed}"])
    return f"{graph};{_pause_filter(kept)}" if kept else graph


def _shot_filter(shot: Shot, crop_width: int, source: str, output: str, name: str) -> str:
    """Build the part of the graph that turns one shot vertical."""
    end = f"setsar=1,format=yuv420p{output}"
    if shot.layout is Layout.FACE:
        position = _crop_position(shot.crops)
        return f"{source}crop={crop_width}:ih:'{position}':0,scale={_WIDTH}:{_HEIGHT},{end}"
    first, second = f"[{name}a]", f"[{name}b]"
    if shot.camera and shot.content:
        return (
            f"{source}split{first}{second};"
            f"{first}{_box_filter(shot.camera, _PANEL)}[{name}top];"
            f"{second}{_box_filter(shot.content, _HEIGHT - _PANEL)}[{name}bottom];"
            f"[{name}top][{name}bottom]vstack,{end}"
        )
    # The background is blurred at a quarter of the size, which is far cheaper and
    # looks the same once it is scaled up.
    small = f"{_WIDTH // 4}:{_HEIGHT // 4}"
    return (
        f"{source}split{first}{second};"
        f"{first}scale={small}:force_original_aspect_ratio=increase,"
        f"crop={small},boxblur=8:2,scale={_WIDTH}:{_HEIGHT}[{name}back];"
        f"{second}scale={_WIDTH}:{_HEIGHT}:force_original_aspect_ratio=decrease:"
        f"force_divisible_by=2[{name}front];"
        f"[{name}back][{name}front]overlay=(W-w)/2:(H-h)/2,{end}"
    )


def _box_filter(box: Box, height: int) -> str:
    return (
        f"crop={box.width}:{box.height}:{box.left}:{box.top},scale={_WIDTH}:{height}:flags=lanczos"
    )


def _pause_filter(kept: Sequence[Part]) -> str:
    """Drop everything outside the kept parts, from the image and the sound."""
    chosen = "+".join(f"gte(t,{p.start:.3f})*lt(t,{p.end:.3f})" for p in kept)
    # Each frame moves back by what was removed before it, so any frame rate works.
    gaps = [(kept[0].start, 0.0)]
    gaps += [(b.start - a.end, b.start) for a, b in zip(kept, kept[1:], strict=False)]
    removed = "+".join(f"{gap:.3f}*gte(T,{start:.3f})" for gap, start in gaps)
    pieces = [
        f"[sound{i}]atrim=start={p.start:.3f}:end={p.end:.3f},asetpts=PTS-STARTPTS[piece{i}]"
        for i, p in enumerate(kept)
    ]
    joined = "".join(f"[piece{i}]" for i in range(len(kept)))
    return (
        f"[framed]select='{chosen}',setpts='PTS-({removed})/TB'[out];"
        f"[0:a:0]asplit={len(kept)}{''.join(f'[sound{i}]' for i in range(len(kept)))};"
        f"{';'.join(pieces)};{joined}concat=n={len(kept)}:v=0:a=1[sound]"
    )


def _crop_position(crops: Sequence[Crop]) -> str:
    """Build an expression that jumps to the crop of each scene as time passes.

    It adds up the differences between scenes instead of nesting ``if`` calls,
    because ffmpeg limits how deep an expression can be nested.
    """
    terms = [str(crops[0].left)]
    for previous, current in zip(crops, crops[1:], strict=False):
        terms.append(f"({current.left - previous.left})*gte(t,{current.start - _SLACK:.4f})")
    return "+".join(terms)
