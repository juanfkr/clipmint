import httpx
import pytest

from clipmint.errors import PipelineError
from clipmint.models import Clip, Sentence, Transcript, Word
from clipmint.pipeline import highlights
from clipmint.pipeline.highlights import Pick, keep_best, split_windows, to_clip


def make_sentences(count: int, seconds: float = 10.0) -> list[Sentence]:
    return [
        Sentence(start=i * seconds, end=(i + 1) * seconds, text=f"Frase {i}.") for i in range(count)
    ]


def make_pick(start_id: int, end_id: int) -> Pick:
    return Pick(start_id=start_id, end_id=end_id, reason="r", score=50, title="t")


def make_clip(start: float, end: float, score: int) -> Clip:
    return Clip(index=1, start=start, end=end, title="t", score=score)


def test_valid_pick_keeps_its_sentences() -> None:
    clip = to_clip(make_pick(2, 5), make_sentences(20), range(20))

    assert clip is not None
    assert (clip.start, clip.end) == (20, 60)


@pytest.mark.parametrize(
    ("start_id", "end_id", "expected"),
    [
        (5, 5, (50, 80)),  # Too short: grows forwards.
        (19, 19, (170, 200)),  # Too short at the end: grows backwards.
        (0, 19, (0, 90)),  # Too long: loses the last sentences.
    ],
)
def test_duration_is_adjusted(start_id: int, end_id: int, expected: tuple[float, float]) -> None:
    clip = to_clip(make_pick(start_id, end_id), make_sentences(20), range(20))

    assert clip is not None
    assert (clip.start, clip.end) == expected


@pytest.mark.parametrize(("start_id", "end_id"), [(-1, 3), (3, 99), (6, 3), (0, 3)])
def test_ids_outside_the_window_are_rejected(start_id: int, end_id: int) -> None:
    assert to_clip(make_pick(start_id, end_id), make_sentences(20), range(2, 10)) is None


def test_impossible_duration_is_rejected() -> None:
    assert to_clip(make_pick(0, 1), make_sentences(2), range(2)) is None
    assert to_clip(make_pick(0, 0), make_sentences(3, seconds=100), range(3)) is None


def test_cuts_move_to_complete_sentences() -> None:
    sentences = make_sentences(20)
    for i in (4, 9):  # Split for their length, so 5 and 10 continue them.
        sentences[i] = sentences[i].model_copy(update={"text": "talvez os"})

    clip = to_clip(make_pick(5, 9), sentences, range(20))

    assert clip is not None
    assert (clip.start, clip.end) == (40, 90)


def test_clip_does_not_end_on_an_open_question() -> None:
    sentences = make_sentences(20)
    sentences[5] = sentences[5].model_copy(update={"text": "Certo?"})

    clip = to_clip(make_pick(2, 5), sentences, range(20))

    assert clip is not None
    assert clip.end != 60


def test_unpunctuated_speech_still_gives_a_clip() -> None:
    sentences = [s.model_copy(update={"text": "a"}) for s in make_sentences(20)]

    clip = to_clip(make_pick(8, 11), sentences, range(20))

    assert clip is not None
    assert (clip.start, clip.end) == (80, 120)


def test_padding_never_exceeds_the_maximum_or_reaches_the_next_sentence() -> None:
    sentences = [
        Sentence(start=0, end=40, text="A."),
        Sentence(start=40.1, end=50, text="B."),
    ]

    clip = to_clip(make_pick(0, 0), sentences, range(2))

    assert clip is not None
    assert clip.end == pytest.approx(40.1)


def test_windows_cover_every_sentence_and_overlap() -> None:
    windows = split_windows(make_sentences(100))

    assert {i for window in windows for i in window} == set(range(100))
    for previous, current in zip(windows, windows[1:], strict=False):
        assert previous.start < current.start < previous.stop


def test_windows_advance_past_a_sentence_longer_than_the_window() -> None:
    windows = split_windows(make_sentences(3, seconds=400))

    assert windows == [range(0, 1), range(1, 2), range(2, 3)]
    assert split_windows([]) == []


def test_best_clips_win_over_overlapping_ones() -> None:
    kept = keep_best([make_clip(0, 60, 50), make_clip(30, 90, 90), make_clip(85, 145, 70)])

    assert [(c.index, c.score) for c in kept] == [(1, 90), (2, 70)]


def fake_ollama(monkeypatch: pytest.MonkeyPatch, handler: httpx.MockTransport) -> None:
    original = httpx.Client

    def create(**options: object) -> httpx.Client:
        return original(transport=handler, base_url="http://ollama")

    monkeypatch.setattr(highlights.httpx, "Client", create)


@pytest.fixture
def transcript() -> Transcript:
    words = [Word(start=i, end=i + 1, text=" a") for i in range(100)]
    return Transcript(language="pt", sentences=make_sentences(10), words=words)


def test_invalid_answer_is_retried(monkeypatch: pytest.MonkeyPatch, transcript: Transcript) -> None:
    valid = '{"clips":[{"start_id":0,"end_id":4,"reason":"r","score":77,"title":"T"}]}'
    answers = iter(['{"clips": [', valid])

    def respond(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/generate":
            return httpx.Response(200, json={})
        return httpx.Response(200, json={"message": {"content": next(answers)}})

    fake_ollama(monkeypatch, httpx.MockTransport(respond))

    clips = highlights.select_from_speech(transcript, lambda _: None)

    assert [(c.title, c.score) for c in clips] == [("T", 77)]


def test_missing_ollama_gives_an_actionable_error(
    monkeypatch: pytest.MonkeyPatch, transcript: Transcript
) -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    fake_ollama(monkeypatch, httpx.MockTransport(refuse))

    with pytest.raises(PipelineError, match="Ollama"):
        highlights.select_from_speech(transcript, lambda _: None)
