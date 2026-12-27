"""Transcription with faster-whisper, grouped into complete sentences."""

import wave
from pathlib import Path

import numpy as np
import numpy.typing as npt

from clipmint import config
from clipmint.isolation import run_isolated
from clipmint.media import ProgressCallback
from clipmint.models import Sentence, Transcript, Word

_SENTENCE_ENDINGS = (".", "?", "!", "…")
_MAX_PAUSE_SECONDS = 2.0
_MAX_SENTENCE_SECONDS = 25.0


def transcribe(audio: Path, terms: str, on_progress: ProgressCallback) -> Transcript:
    """Transcribe a 16 kHz mono WAV file in a separate process."""
    return run_isolated(_transcribe, audio, terms, on_progress=on_progress)


def is_complete(sentence: Sentence, following: Sentence | None) -> bool:
    """Tell whether speech really stops here, instead of being split for its length."""
    return (
        following is None
        or sentence.text.endswith(_SENTENCE_ENDINGS)
        or following.start - sentence.end > _MAX_PAUSE_SECONDS
    )


def group_sentences(words: list[Word]) -> list[Sentence]:
    """Join words into sentences.

    Whisper segments often stop mid-sentence, so they are unsuitable as places to
    cut. A sentence ends at final punctuation, at a long pause, or when it gets so
    long that the punctuation is probably missing. In that case it is split at its
    last comma, if there is one.
    """
    sentences: list[Sentence] = []
    current: list[Word] = []

    def close(count: int) -> None:
        part = current[:count]
        if part:
            text = "".join(word.text for word in part).strip()
            sentences.append(Sentence(start=part[0].start, end=part[-1].end, text=text))
            del current[:count]

    for word in words:
        if current and word.start - current[-1].end > _MAX_PAUSE_SECONDS:
            close(len(current))
        while current and word.end - current[0].start > _MAX_SENTENCE_SECONDS:
            commas = [i for i, w in enumerate(current, start=1) if w.text.rstrip().endswith(",")]
            close(commas[-1] if commas else len(current))
        current.append(word)
        if word.text.rstrip().endswith(_SENTENCE_ENDINGS):
            close(len(current))
    close(len(current))
    return sentences


def _read_samples(audio: Path) -> npt.NDArray[np.float32]:
    """Load a 16-bit mono WAV file as floats between -1 and 1.

    Passing samples to faster-whisper also avoids its PyAV-based decoder, which
    is incompatible with recent PyAV releases.
    """
    with wave.open(str(audio)) as file:
        pcm = np.frombuffer(file.readframes(file.getnframes()), dtype=np.int16)
    return pcm.astype(np.float32) / np.float32(32768)


def _transcribe(on_progress: ProgressCallback, audio: Path, terms: str) -> Transcript:
    """Load the model and transcribe; runs in the child process."""
    from faster_whisper import WhisperModel  # Imported here to keep the parent light.

    samples = _read_samples(audio)
    model = WhisperModel(
        config.WHISPER_MODEL,
        device="cpu",
        compute_type="int8",
        cpu_threads=config.WHISPER_THREADS,
    )
    segments, info = model.transcribe(
        samples,
        vad_filter=True,
        word_timestamps=True,
        # Noise and rare languages make Whisper repeat itself. Fewer decoding attempts
        # and no memory of the previous text keep such audio from taking many times longer.
        temperature=[0.0, 0.4],
        condition_on_previous_text=False,
        # Only words that are really said: Whisper may insert others, such as the title.
        hotwords=terms or None,
    )
    words: list[Word] = []
    for segment in segments:
        words += [Word(start=w.start, end=w.end, text=w.word) for w in segment.words or []]
        on_progress(min(1.0, segment.end / info.duration))
    return Transcript(language=info.language, sentences=group_sentences(words), words=words)
