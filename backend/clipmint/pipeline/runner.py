"""Run the pipeline stages in order, skipping those already done."""

import logging
from collections.abc import Callable

from clipmint.errors import PipelineError
from clipmint.media import MediaInfo, ProgressCallback
from clipmint.models import Clip, Layout, Stage
from clipmint.pipeline import audio_peaks, highlights, ingest, reframe, render, transcribe
from clipmint.storage import VideoFolder

logger = logging.getLogger(__name__)

type StageCallback = Callable[[Stage, float], None]


def process(folder: VideoFolder, on_progress: StageCallback) -> None:
    """Produce every clip of a video.

    A stage is skipped when its output file exists. Since outputs are only moved
    into place when complete, running this again resumes an interrupted video.

    Raises:
        PipelineError: If a stage fails for a reason the user should know.
    """

    def report(stage: Stage) -> ProgressCallback:
        on_progress(stage, 0.0)
        return lambda value: on_progress(stage, value)

    progress = report(Stage.IMPORT)
    if folder.source_path is None:
        _download(folder, progress)
    folder.publish()
    source = folder.source_path
    if source is None:
        raise PipelineError("O vídeo original não foi encontrado.")
    info = ingest.check_source(source)

    progress = report(Stage.AUDIO)
    if not folder.audio_path.exists():
        ingest.extract_audio(source, folder.audio_path, info.duration, progress)

    progress = report(Stage.TRANSCRIBE)
    if not folder.transcript_path.exists():
        folder.write_transcript(transcribe.transcribe(folder.audio_path, progress))

    progress = report(Stage.SELECT)
    if not folder.clips_path.exists():
        folder.write_clips(_select(folder, info, progress))

    progress = report(Stage.RENDER)
    clips = folder.read_clips()
    for position, clip in enumerate(clips):
        if clip.layout is None or not folder.clip_path(clip.index).exists():
            _render(folder, info, clip, None, _part(progress, position, len(clips)))


def change_layout(folder: VideoFolder, index: int, layout: Layout) -> None:
    """Render an existing clip again with the layout chosen by the user."""
    source = folder.source_path
    clip = next((c for c in folder.read_clips() if c.index == index), None)
    if source is None or clip is None:
        raise PipelineError("O clip não foi encontrado.")
    _render(folder, ingest.check_source(source), clip, layout, lambda _: None)


def _download(folder: VideoFolder, on_progress: ProgressCallback) -> None:
    status = folder.read_status()
    if status.source_url is None:
        raise PipelineError("O vídeo original não foi encontrado.")
    title = ingest.download(status.source_url, folder.path, on_progress)
    status = folder.read_status()
    status.title = title
    folder.write_status(status)


def _select(folder: VideoFolder, info: MediaInfo, on_progress: ProgressCallback) -> list[Clip]:
    """Select from speech when possible, and from loudness otherwise."""
    transcript = folder.read_transcript()
    clips: list[Clip] = []
    if highlights.has_enough_speech(transcript, info.duration):
        clips = highlights.select_from_speech(transcript, on_progress)
    if not clips:
        logger.info("Selecting clips of %s from audio peaks", folder.id)
        clips = audio_peaks.select_from_audio(audio_peaks.read_levels(folder.audio_path))
    if not clips:
        raise PipelineError("Nenhum trecho adequado foi encontrado.")
    return clips


def _render(
    folder: VideoFolder,
    info: MediaInfo,
    clip: Clip,
    layout: Layout | None,
    on_progress: ProgressCallback,
) -> None:
    """Render one clip and record the layout it ended up with."""
    source = folder.source_path
    assert source is not None
    framing = reframe.plan_framing(source, info, clip, layout)
    render.render_clip(source, clip, framing, folder.clip_path(clip.index), on_progress)
    folder.write_clips(
        [
            c.model_copy(update={"layout": framing.layout}) if c.index == clip.index else c
            for c in folder.read_clips()
        ]
    )


def _part(on_progress: ProgressCallback, position: int, total: int) -> ProgressCallback:
    """Map the progress of one item to the progress of the whole list."""
    return lambda value: on_progress((position + value) / total)
