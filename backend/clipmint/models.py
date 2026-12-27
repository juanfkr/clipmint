"""Data exchanged between pipeline stages, stored on disk and sent to the UI."""

from datetime import datetime
from enum import StrEnum
from typing import Self

from pydantic import BaseModel, Field, model_validator

from clipmint import config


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
    SPLIT = "split"
    MIXED = "mixed"
    """Different layouts in different scenes; a result, never a choice."""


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
    layout: Layout | None = None
    """Layout used in the rendered file; None until the clip is rendered."""
    chosen_layout: Layout | None = None
    """Layout the user asked for; None picks one for each scene."""
    cut_pauses: bool = False
    length: float | None = None
    """Seconds in the rendered file, which is shorter than the excerpt without pauses."""
    revision: int = 0
    """How many times the clip was rendered."""

    @property
    def duration(self) -> float:
        """Length of the clip in seconds."""
        return self.end - self.start


class ClipEdit(BaseModel):
    """What the user can change in a clip."""

    start: float = Field(ge=0, allow_inf_nan=False)
    end: float = Field(allow_inf_nan=False)
    layout: Layout | None = None
    cut_pauses: bool = True

    @model_validator(mode="after")
    def _check(self) -> Self:
        if not config.MIN_EDIT_SECONDS <= self.end - self.start <= config.MAX_EDIT_SECONDS:
            raise ValueError("invalid duration")
        if self.layout is Layout.MIXED:
            raise ValueError("mixed cannot be chosen")
        return self


class VideoStatus(BaseModel):
    """Progress of one video through the pipeline."""

    id: str
    title: str
    source_url: str | None = None
    terms: str = ""
    """Names and jargon said in the video, to help the transcription spell them."""
    created_at: datetime
    state: State = State.QUEUED
    stage: Stage | None = None
    progress: float = Field(default=0.0, ge=0.0, le=1.0)
    """Progress within the current stage, from 0 to 1."""
    error: str | None = None
