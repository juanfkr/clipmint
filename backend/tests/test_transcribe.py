from clipmint.models import Word
from clipmint.pipeline.transcribe import group_sentences


def test_sentences_end_at_punctuation_and_long_pauses() -> None:
    words = [
        Word(start=0, end=1, text=" Olá,"),
        Word(start=1, end=2, text=" mundo."),
        Word(start=2, end=3, text=" Sem"),
        Word(start=3, end=4, text=" ponto"),
        Word(start=10, end=11, text=" Depois"),
    ]

    sentences = group_sentences(words)

    assert [s.text for s in sentences] == ["Olá, mundo.", "Sem ponto", "Depois"]
    assert (sentences[0].start, sentences[0].end) == (0, 2)


def test_long_sentence_is_split_at_its_last_comma() -> None:
    words = [Word(start=i, end=i + 1, text=" a," if i == 14 else " a") for i in range(30)]

    sentences = group_sentences([*words, Word(start=30, end=31, text=" fim.")])

    assert [(s.start, s.end) for s in sentences] == [(0, 15), (15, 31)]


def test_text_without_punctuation_is_still_split() -> None:
    words = [Word(start=i, end=i + 1, text=" a") for i in range(60)]

    assert all(s.end - s.start <= 25 for s in group_sentences(words))
