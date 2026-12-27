"""Integration tests: real ffmpeg on a generated video, with fake AI models."""

import json
import subprocess
from pathlib import Path

import pytest

from clipmint.errors import PipelineError
from clipmint.models import Clip, ClipEdit, Layout, Sentence, Stage, Transcript, Word
from clipmint.pipeline import ingest, runner
from clipmint.pipeline.pauses import Part
from clipmint.pipeline.reframe import Box, Crop, Framing, Shot
from clipmint.pipeline.render import render_clip
from clipmint.storage import VideoFolder, VideoStore


def make_video(path: Path, seconds: int, *, audio: bool = True) -> None:
    command = ["ffmpeg", "-v", "error", "-f", "lavfi", "-i"]
    command += [f"testsrc2=size=320x180:rate=10:duration={seconds}"]
    if audio:
        command += ["-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}"]
    subprocess.run([*command, "-c:v", "libx264", "-preset", "ultrafast", str(path)], check=True)


@pytest.fixture(scope="module")
def video(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("video") / "sample.mp4"
    make_video(path, 40)
    return path


@pytest.fixture
def folder(tmp_path: Path, video: Path, monkeypatch: pytest.MonkeyPatch) -> VideoFolder:
    store = VideoStore(tmp_path / "data")
    folder = store.new_folder("Video")
    (folder.path / "source.mp4").symlink_to(video)
    store.enqueue(folder, "Sample")

    words = [Word(start=i / 2, end=(i + 1) / 2, text=" a") for i in range(80)]
    transcript = Transcript(
        language="pt", sentences=[Sentence(start=0, end=40, text="a")], words=words
    )
    clip = Clip(index=1, start=5, end=35, title="Teste", score=90)
    monkeypatch.setattr(runner.transcribe, "transcribe", lambda *_: transcript)
    monkeypatch.setattr(runner.highlights, "select_from_speech", lambda *_: [clip])
    return folder


def probe_streams(path: Path) -> dict[str, dict[str, object]]:
    command = ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(path)]
    output = subprocess.run(command, capture_output=True, check=True).stdout
    return {stream["codec_type"]: stream for stream in json.loads(output)["streams"]}


def test_pipeline_renders_vertical_clips_and_resumes(
    folder: VideoFolder, monkeypatch: pytest.MonkeyPatch
) -> None:
    stages: list[Stage] = []
    runner.process(folder, lambda stage, _: stages.append(stage))

    assert list(dict.fromkeys(stages)) == list(Stage)
    [clip] = folder.read_clips()
    assert clip.layout is Layout.FIT  # The test pattern has no faces.
    streams = probe_streams(folder.clip_path(1))
    assert (streams["video"]["width"], streams["video"]["height"]) == (1080, 1920)
    assert float(str(streams["video"]["duration"])) == pytest.approx(30, abs=0.2)
    assert float(str(streams["audio"]["duration"])) == pytest.approx(30, abs=0.2)

    # Running again must reuse everything instead of repeating the work.
    def fail(*_: object) -> None:
        raise AssertionError("stage was repeated")

    monkeypatch.setattr(runner.transcribe, "transcribe", fail)
    monkeypatch.setattr(runner.render, "render_clip", fail)
    runner.process(folder, lambda *_: None)


def test_user_can_edit_a_clip(folder: VideoFolder) -> None:
    runner.process(folder, lambda *_: None)

    runner.edit_clip(folder, 1, ClipEdit(start=30, end=60, layout=Layout.FACE))

    [clip] = folder.read_clips()
    assert clip.layout is Layout.FACE
    assert (clip.start, clip.end, clip.revision) == (30, 40, 2)  # The video has 40 seconds.
    streams = probe_streams(folder.clip_path(1))
    assert (streams["video"]["width"], streams["video"]["height"]) == (1080, 1920)
    assert float(str(streams["video"]["duration"])) == pytest.approx(10, abs=0.2)


def test_failed_edit_keeps_the_clip(folder: VideoFolder) -> None:
    runner.process(folder, lambda *_: None)
    before = folder.read_clips()

    with pytest.raises(PipelineError, match="webcam"):
        runner.edit_clip(folder, 1, ClipEdit(start=0, end=10, layout=Layout.SPLIT))
    with pytest.raises(PipelineError, match="fim do vídeo"):
        runner.edit_clip(folder, 1, ClipEdit(start=39, end=50))

    assert folder.read_clips() == before


def test_pauses_are_cut_from_image_and_sound(tmp_path: Path) -> None:
    source, output = tmp_path / "source.mp4", tmp_path / "out.mp4"
    make_video(source, 12)
    clip = Clip(index=1, start=1, end=11, title="t", score=1)
    camera, content = Box(200, 20, 80, 56), Box(60, 0, 168, 180)
    shots = (
        Shot(0, Layout.FIT),
        Shot(3, Layout.FACE, (Crop(3, 20), Crop(5, 100))),
        Shot(6, Layout.SPLIT, camera=camera, content=content),
    )
    kept = [Part(0, 2), Part(4, 7.5), Part(8, 10)]

    render_clip(source, clip, Framing(shots, 100), kept, output, lambda _: None)

    streams = probe_streams(output)
    assert (streams["video"]["width"], streams["video"]["height"]) == (1080, 1920)
    assert float(str(streams["video"]["duration"])) == pytest.approx(7.5, abs=0.15)
    assert float(str(streams["audio"]["duration"])) == pytest.approx(7.5, abs=0.05)


def test_video_fails_when_the_llm_finds_nothing(
    folder: VideoFolder, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runner.highlights, "select_from_speech", lambda *_: [])

    with pytest.raises(PipelineError, match="Nenhum trecho"):
        runner.process(folder, lambda *_: None)

    assert not folder.clips_path.exists()


def test_video_with_little_speech_is_rejected_before_the_llm(
    folder: VideoFolder, monkeypatch: pytest.MonkeyPatch
) -> None:
    words = [Word(start=i, end=i + 1, text=" a") for i in range(20)]  # 30 words per minute.
    transcript = Transcript(
        language="pt", sentences=[Sentence(start=0, end=20, text="a")], words=words
    )
    monkeypatch.setattr(runner.transcribe, "transcribe", lambda *_: transcript)

    def fail(*_: object) -> None:
        raise AssertionError("the LLM was called")

    monkeypatch.setattr(runner.highlights, "select_from_speech", fail)

    with pytest.raises(PipelineError, match="pouca fala"):
        runner.process(folder, lambda *_: None)

    assert not folder.clips_path.exists()


@pytest.mark.parametrize(
    ("seconds", "audio", "message"), [(10, True, "30 segundos"), (31, False, "áudio")]
)
def test_unusable_videos_are_rejected(
    tmp_path: Path, seconds: int, audio: bool, message: str
) -> None:
    path = tmp_path / "bad.mp4"
    make_video(path, seconds, audio=audio)

    with pytest.raises(PipelineError, match=message):
        ingest.check_source(path)


def test_non_video_file_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "notes.mp4"
    path.write_text("not a video")

    with pytest.raises(PipelineError, match="válido"):
        ingest.check_source(path)
