"""Run the pipeline stages in order, skipping those already done."""

from collections.abc import Callable

from clipmint import config
from clipmint.errors import PipelineError
from clipmint.media import MediaInfo, ProgressCallback
from clipmint.models import Clip, ClipEdit, Stage
from clipmint.pipeline import highlights, ingest, pauses, reframe, render, transcribe
from clipmint.storage import VideoFolder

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
        terms = folder.read_status().terms
        folder.write_transcript(transcribe.transcribe(folder.audio_path, terms, progress))

    progress = report(Stage.SELECT)
    if not folder.clips_path.exists():
        folder.write_clips(_select(folder, info, progress))

    progress = report(Stage.RENDER)
    clips = folder.read_clips()
    for position, clip in enumerate(clips):
        if clip.layout is None or not folder.clip_path(clip.index).exists():
            _render(folder, info, clip, _part(progress, position, len(clips)))


def edit_clip(folder: VideoFolder, index: int, edit: ClipEdit) -> None:
    """Render an existing clip again with the settings chosen by the user."""
    source = folder.source_path
    clip = next((c for c in folder.read_clips() if c.index == index), None)
    if source is None or clip is None:
        raise PipelineError("O clip não foi encontrado.")
    info = ingest.check_source(source)
    end = min(edit.end, info.duration)
    if end - edit.start < config.MIN_EDIT_SECONDS:
        raise PipelineError("O trecho escolhido passa do fim do vídeo.")
    changes = {
        "start": edit.start,
        "end": end,
        "chosen_layout": edit.layout,
        "cut_pauses": edit.cut_pauses,
    }
    _render(folder, info, clip.model_copy(update=changes), lambda _: None)


def _download(folder: VideoFolder, on_progress: ProgressCallback) -> None:
    status = folder.read_status()
    if status.source_url is None:
        raise PipelineError("O vídeo original não foi encontrado.")
    title = ingest.download(status.source_url, folder.path, on_progress)
    status = folder.read_status()
    status.title = title
    folder.write_status(status)


def _select(folder: VideoFolder, info: MediaInfo, on_progress: ProgressCallback) -> list[Clip]:
    """Select from speech, rejecting videos that have too little of it."""
    transcript = folder.read_transcript()
    if not highlights.has_enough_speech(transcript, info.duration):
        raise PipelineError("O vídeo tem pouca fala, que é necessária para escolher os trechos.")
    clips = highlights.select_from_speech(transcript, on_progress)
    if not clips:
        raise PipelineError("Nenhum trecho adequado foi encontrado.")
    return clips


def _render(
    folder: VideoFolder, info: MediaInfo, clip: Clip, on_progress: ProgressCallback
) -> None:
    """Render one clip and record its settings and what they resulted in."""
    source = folder.source_path
    assert source is not None
    framing = reframe.plan_framing(source, info, clip)
    kept = pauses.plan_kept(folder.audio_path, clip) if clip.cut_pauses else []
    render.render_clip(source, clip, framing, kept, folder.clip_path(clip.index), on_progress)
    rendered = clip.model_copy(
        update={
            "layout": framing.layout,
            "length": round(sum(part.duration for part in kept) or clip.duration, 2),
            "revision": clip.revision + 1,
        }
    )
    folder.write_clips([rendered if c.index == clip.index else c for c in folder.read_clips()])


def _part(on_progress: ProgressCallback, position: int, total: int) -> ProgressCallback:
    """Map the progress of one item to the progress of the whole list."""
    return lambda value: on_progress((position + value) / total)
