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


def transcribe(audio: Path, on_progress: ProgressCallback) -> Transcript:
    """Transcribe a 16 kHz mono WAV file in a separate process."""
    return run_isolated(_transcribe, audio, on_progress=on_progress)


def group_sentences(words: list[Word]) -> list[Sentence]:
    """Join words into sentences.

    Whisper segments often stop mid-sentence, so they are unsuitable as places to
    cut. A sentence ends at final punctuation, at a long pause, or when it gets so
    long that the punctuation is probably missing.
    """
    sentences: list[Sentence] = []
    current: list[Word] = []

    def close() -> None:
        if current:
            text = "".join(word.text for word in current).strip()
            sentences.append(Sentence(start=current[0].start, end=current[-1].end, text=text))
            current.clear()

    for word in words:
        if current and (
            word.start - current[-1].end > _MAX_PAUSE_SECONDS
            or word.end - current[0].start > _MAX_SENTENCE_SECONDS
        ):
            close()
        current.append(word)
        if word.text.rstrip().endswith(_SENTENCE_ENDINGS):
            close()
    close()
    return sentences


def _read_samples(audio: Path) -> npt.NDArray[np.float32]:
    """Load a 16-bit mono WAV file as floats between -1 and 1.

    Passing samples to faster-whisper also avoids its PyAV-based decoder, which
    is incompatible with recent PyAV releases.
    """
    with wave.open(str(audio)) as file:
        pcm = np.frombuffer(file.readframes(file.getnframes()), dtype=np.int16)
    return pcm.astype(np.float32) / np.float32(32768)


def _transcribe(on_progress: ProgressCallback, audio: Path) -> Transcript:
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
    )
    words: list[Word] = []
    for segment in segments:
        words += [Word(start=w.start, end=w.end, text=w.word) for w in segment.words or []]
        on_progress(min(1.0, segment.end / info.duration))
    return Transcript(language=info.language, sentences=group_sentences(words), words=words)
