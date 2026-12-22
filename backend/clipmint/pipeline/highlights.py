"""Clip selection from the transcript, using a local LLM through Ollama.

A small model is good at judging text but unreliable with numbers. It therefore
only points at numbered sentences; this module computes the times, enforces the
duration limits and removes overlaps.
"""

import logging
from collections.abc import Sequence

import httpx
from pydantic import BaseModel, Field, ValidationError

from clipmint import config
from clipmint.errors import PipelineError
from clipmint.media import ProgressCallback
from clipmint.models import Clip, Method, Sentence, Transcript

logger = logging.getLogger(__name__)

_END_PADDING_SECONDS = 0.3
_MAX_OVERLAP = 0.1

_PROMPT = """\
You are a video editor choosing excerpts of a long video to publish as short clips.

Below is part of the transcript. Each line is: [id] start time in seconds, text.
Choose the {count} best excerpts, or fewer if the rest is weak. Each excerpt must:
- last between {minimum:.0f} and {maximum:.0f} seconds, which usually takes several lines;
- make sense to someone who has not seen the rest of the video;
- open with a strong idea, question or story and finish the thought.
Ignore greetings, sponsor messages and announcements of what comes next.

For each excerpt return start_id and end_id (first and last line, inclusive), a short
reason, a score from 1 (dull) to 100 (irresistible) and a catchy title. Use the whole
range of scores. Write reason and title in this language: {language}.

{lines}
"""


class Pick(BaseModel):
    """One excerpt proposed by the LLM. Field order is the generation order."""

    start_id: int
    end_id: int
    reason: str
    score: int = Field(ge=1, le=100)
    title: str = Field(min_length=1)


class Picks(BaseModel):
    """Full answer of the LLM for one window."""

    clips: list[Pick] = Field(max_length=config.CLIPS_PER_WINDOW)


def has_enough_speech(transcript: Transcript, duration: float) -> bool:
    """Tell whether there is enough text for the LLM to judge."""
    return len(transcript.words) / (duration / 60) >= config.MIN_WORDS_PER_MINUTE


def select_from_speech(transcript: Transcript, on_progress: ProgressCallback) -> list[Clip]:
    """Choose the best excerpts of a transcript.

    Returns:
        Clips in descending score order. Empty if the LLM gave no usable answer.

    Raises:
        PipelineError: If Ollama is not running or the model is not installed.
    """
    sentences = transcript.sentences
    windows = split_windows(sentences)
    candidates: list[Clip] = []
    with httpx.Client(base_url=config.OLLAMA_URL, timeout=config.LLM_TIMEOUT_SECONDS) as client:
        try:
            for number, window in enumerate(windows, start=1):
                for pick in _ask(client, sentences, window, transcript.language):
                    clip = to_clip(pick, sentences, window)
                    if clip is not None:
                        candidates.append(clip)
                on_progress(number / len(windows))
        finally:
            _unload_model(client)
    return keep_best(candidates)


def split_windows(sentences: Sequence[Sentence]) -> list[range]:
    """Split sentences into overlapping index ranges short enough for the LLM."""
    windows: list[range] = []
    first = 0
    while first < len(sentences):
        limit = sentences[first].start + config.WINDOW_SECONDS
        last = first
        while last + 1 < len(sentences) and sentences[last + 1].end <= limit:
            last += 1
        windows.append(range(first, last + 1))
        if last + 1 == len(sentences):
            break
        resume = sentences[last].end - config.WINDOW_OVERLAP_SECONDS
        first = next(
            (i for i in range(first + 1, last + 1) if sentences[i].start >= resume), last + 1
        )
    return windows


def to_clip(pick: Pick, sentences: Sequence[Sentence], window: range) -> Clip | None:
    """Turn a pick into a clip with a valid duration, or None if that is impossible.

    Short picks grow forwards first, since what follows usually completes the idea.
    Long picks lose their last sentences, which keeps the opening intact.
    """
    first, last = pick.start_id, pick.end_id
    if first not in window or last not in window or first > last:
        return None

    def duration(start: int, end: int) -> float:
        return sentences[end].end - sentences[start].start

    while last > first and duration(first, last) > config.MAX_CLIP_SECONDS:
        last -= 1
    while duration(first, last) < config.MIN_CLIP_SECONDS:
        if last + 1 < len(sentences) and duration(first, last + 1) <= config.MAX_CLIP_SECONDS:
            last += 1
        elif first > 0 and duration(first - 1, last) <= config.MAX_CLIP_SECONDS:
            first -= 1
        else:
            return None
    if duration(first, last) > config.MAX_CLIP_SECONDS:
        return None

    start, end = sentences[first].start, sentences[last].end
    next_start = sentences[last + 1].start if last + 1 < len(sentences) else end
    padded = min(end + _END_PADDING_SECONDS, max(end, next_start), start + config.MAX_CLIP_SECONDS)
    return Clip(
        index=1,
        start=start,
        end=padded,
        title=pick.title.strip(),
        reason=pick.reason.strip(),
        score=pick.score,
        method=Method.SPEECH,
    )


def keep_best(candidates: Sequence[Clip], max_clips: int = config.MAX_CLIPS) -> list[Clip]:
    """Keep the highest scores, dropping clips that overlap a better one."""
    kept: list[Clip] = []
    for clip in sorted(candidates, key=lambda c: c.score, reverse=True):
        if len(kept) == max_clips:
            break
        if all(_overlap(clip, other) <= _MAX_OVERLAP for other in kept):
            kept.append(clip.model_copy(update={"index": len(kept) + 1}))
    return kept


def _overlap(a: Clip, b: Clip) -> float:
    """Return the shared time as a fraction of the shorter clip."""
    shared = min(a.end, b.end) - max(a.start, b.start)
    return max(0.0, shared) / min(a.duration, b.duration)


def _ask(
    client: httpx.Client, sentences: Sequence[Sentence], window: range, language: str
) -> list[Pick]:
    """Query the LLM about one window, retrying when the answer is invalid."""
    prompt = _PROMPT.format(
        count=config.CLIPS_PER_WINDOW,
        minimum=config.MIN_CLIP_SECONDS,
        maximum=config.MAX_CLIP_SECONDS,
        language=language,
        lines="\n".join(f"[{i}] {sentences[i].start:.0f}s {sentences[i].text}" for i in window),
    )
    for attempt in range(1, config.LLM_ATTEMPTS + 1):
        try:
            return Picks.model_validate_json(_chat(client, prompt, seed=attempt)).clips
        except ValidationError as error:
            logger.warning("Invalid LLM answer on attempt %d: %s", attempt, error)
    return []


def _chat(client: httpx.Client, prompt: str, seed: int) -> str:
    """Send one message to Ollama and return the text of the answer."""
    try:
        response = client.post(
            "/api/chat",
            json={
                "model": config.LLM_MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "format": Picks.model_json_schema(),
                "think": False,
                "stream": False,
                "keep_alive": "5m",
                "options": {
                    "num_ctx": config.LLM_CONTEXT_TOKENS,
                    "num_predict": config.LLM_MAX_OUTPUT_TOKENS,
                    "temperature": 0.2,
                    "seed": seed,
                },
            },
        )
        response.raise_for_status()
    except httpx.HTTPStatusError as error:
        if error.response.status_code == httpx.codes.NOT_FOUND:
            raise PipelineError(
                f"Modelo não encontrado. Rode: ollama pull {config.LLM_MODEL}"
            ) from error
        raise PipelineError(f"O Ollama retornou um erro: {error.response.text}") from error
    except httpx.HTTPError as error:
        raise PipelineError(
            "Não foi possível falar com o Ollama. Verifique se ele está aberto e tente de novo."
        ) from error
    content: str = response.json()["message"]["content"]
    return content


def _unload_model(client: httpx.Client) -> None:
    """Free the memory used by the LLM; failing to do so is not an error."""
    try:
        client.post("/api/generate", json={"model": config.LLM_MODEL, "keep_alive": 0}, timeout=10)
    except httpx.HTTPError:
        logger.warning("Could not unload the LLM")
