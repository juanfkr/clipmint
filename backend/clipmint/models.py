"""Data exchanged between pipeline stages, stored on disk and sent to the UI."""

from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, Field


class State(StrEnum):
    """Lifecycle of a video in the queue."""

    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"


class Stage(StrEnum):
    """Pipeline stages, in execution order."""

    IMPORT = "import"
    AUDIO = "audio"
    TRANSCRIBE = "transcribe"
    SELECT = "select"
    RENDER = "render"


class Layout(StrEnum):
    """How a source frame is fitted into the vertical output."""

    FACE = "face"
    FIT = "fit"


class Method(StrEnum):
    """What a clip was selected from."""

    SPEECH = "speech"
    AUDIO = "audio"


class Sentence(BaseModel):
    """A transcribed sentence, with times in seconds."""

    start: float
    end: float
    text: str


class Word(BaseModel):
    """A transcribed word, with times in seconds."""

    start: float
    end: float
    text: str


class Transcript(BaseModel):
    """Full transcription of a video."""

    language: str
    sentences: list[Sentence]
    words: list[Word]


class Clip(BaseModel):
    """An excerpt of the source video chosen to become a short clip."""

    index: int = Field(ge=1)
    start: float
    end: float
    title: str
    reason: str = ""
    score: int = Field(ge=0, le=100)
    method: Method
    layout: Layout | None = None
    """Layout used in the rendered file; None until the clip is rendered."""

    @property
    def duration(self) -> float:
        """Length of the clip in seconds."""
        return self.end - self.start


class VideoStatus(BaseModel):
    """Progress of one video through the pipeline."""

    id: str
    title: str
    source_url: str | None = None
    created_at: datetime
    state: State = State.QUEUED
    stage: Stage | None = None
    progress: float = Field(default=0.0, ge=0.0, le=1.0)
    """Progress within the current stage, from 0 to 1."""
    error: str | None = None
