"""Tests de découpage en chunks.

Tous les tests utilisent un compteur de tokens factice (1 mot = 1 token) :
les résultats sont calculables à la main, et aucun tokenizer n'est
téléchargé. Le vrai tokenizer n'intervient que dans scripts/chunk_stats.py.
"""

import dataclasses

import pytest

from ragcours.chunking import Chunk, chunk_pages, split_recursive
from ragcours.loader import Page


def count_words(text: str) -> int:
    """Compteur factice : un mot = un token."""
    return len(text.split())


def words(prefix: str, n: int) -> str:
    """Texte de n mots tous distincts : "a0 a1 a2 ..."."""
    return " ".join(f"{prefix}{i}" for i in range(n))


def page(text: str, number: int = 1, source: str = "doc.pdf", course: str = "stat") -> Page:
    return Page(text=text, source=source, page=number, course=course)


STRATEGIES = ["fixed", "recursive"]


# --------------------------------------------------------------------------
# split_recursive
# --------------------------------------------------------------------------
def test_split_recursive_short_text_is_one_piece():
    assert split_recursive("a b c", max_tokens=10, count_tokens=count_words) == ["a b c"]


def test_split_recursive_preserves_text_exactly():
    text = f"{words('p', 8)}\n\n{words('q', 3)}\n{words('r', 9)}. {words('s', 4)}"
    pieces = split_recursive(text, max_tokens=5, count_tokens=count_words)
    assert "".join(pieces) == text


def test_split_recursive_prefers_paragraph_boundaries():
    text = f"{words('a', 4)}\n\n{words('b', 4)}"
    pieces = split_recursive(text, max_tokens=5, count_tokens=count_words)
    assert pieces == [words("a", 4) + "\n\n", words("b", 4)]


def test_split_recursive_falls_back_to_finer_separators():
    # Un seul paragraphe trop long, mais découpable en lignes.
    text = f"{words('a', 3)}\n{words('b', 3)}\n{words('c', 3)}"
    pieces = split_recursive(text, max_tokens=4, count_tokens=count_words)
    assert all(count_words(p) <= 4 for p in pieces)
    assert len(pieces) == 3


def test_split_recursive_keeps_unsplittable_piece():
    # Plus aucun séparateur disponible : le texte est renvoyé tel quel.
    assert split_recursive("a b c", 1, count_words, separators=()) == ["a b c"]


# --------------------------------------------------------------------------
# chunk_pages : propriétés communes aux deux stratégies
# --------------------------------------------------------------------------
@pytest.mark.parametrize("strategy", STRATEGIES)
def test_no_chunk_exceeds_chunk_size(strategy):
    pages = [page(words("a", 40), 1), page(words("b", 25), 2)]
    chunks = chunk_pages(pages, chunk_size=10, overlap=2, count_tokens=count_words, strategy=strategy)
    assert all(c.n_tokens <= 10 for c in chunks)


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_every_word_is_in_some_chunk(strategy):
    pages = [page(words("a", 40), 1), page(f"{words('b', 7)}\n\n{words('c', 12)}", 2)]
    chunks = chunk_pages(pages, chunk_size=10, overlap=3, count_tokens=count_words, strategy=strategy)
    original = set(" ".join(p.text for p in pages).split())
    covered = set(" ".join(c.text for c in chunks).split())
    assert covered == original


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_n_tokens_matches_text(strategy):
    chunks = chunk_pages([page(words("a", 30))], 8, 2, count_words, strategy=strategy)
    assert all(c.n_tokens == count_words(c.text) for c in chunks)


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_chunk_spanning_two_pages_has_page_range(strategy):
    pages = [page(words("a", 3), 1), page(words("b", 3), 2)]
    chunks = chunk_pages(pages, 10, 0, count_words, strategy=strategy)
    assert len(chunks) == 1
    assert (chunks[0].page_start, chunks[0].page_end) == (1, 2)


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_original_page_numbers_are_kept(strategy):
    # La page 2 a été écartée par le loader : on passe de 1 à 3.
    pages = [page(words("a", 3), 1), page(words("b", 3), 3)]
    chunks = chunk_pages(pages, 10, 0, count_words, strategy=strategy)
    assert chunks[0].page_end == 3


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_chunks_never_mix_two_documents(strategy):
    pages = [
        page(words("a", 3), 1, source="biau.pdf"),
        page(words("b", 3), 1, source="dqn.pdf", course="rl"),
    ]
    chunks = chunk_pages(pages, 10, 0, count_words, strategy=strategy)
    assert [(c.source, c.course) for c in chunks] == [("biau.pdf", "stat"), ("dqn.pdf", "rl")]
    assert "a0" not in chunks[1].text


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_ids_are_unique_and_deterministic(strategy):
    pages = [page(words("a", 50), 1), page(words("b", 50), 2)]
    first = chunk_pages(pages, 10, 3, count_words, strategy=strategy)
    second = chunk_pages(pages, 10, 3, count_words, strategy=strategy)
    ids = [c.chunk_id for c in first]
    assert len(ids) == len(set(ids))
    assert ids == [c.chunk_id for c in second]
    assert ids[0] == "doc.pdf::0000"


# --------------------------------------------------------------------------
# Recouvrement (stratégie "fixed" : 1 atome = 1 mot = 1 token)
# --------------------------------------------------------------------------
def test_fixed_consecutive_chunks_share_exactly_overlap_words():
    chunks = chunk_pages([page(words("a", 30))], 10, 3, count_words, strategy="fixed")
    for previous, current in zip(chunks, chunks[1:]):
        assert previous.text.split()[-3:] == current.text.split()[:3]


def test_fixed_without_overlap_partitions_the_text():
    text = words("a", 25)
    chunks = chunk_pages([page(text)], 10, 0, count_words, strategy="fixed")
    assert [c.n_tokens for c in chunks] == [10, 10, 5]
    assert " ".join(c.text for c in chunks) == text


def test_large_overlap_still_terminates():
    # overlap = chunk_size - 1 : chaque chunk n'avance que d'un mot,
    # mais il avance toujours (pas de boucle infinie).
    chunks = chunk_pages([page(words("a", 20))], 5, 4, count_words, strategy="fixed")
    assert len(chunks) == 16  # départs aux mots 0, 1, ..., 15


# --------------------------------------------------------------------------
# Différence entre les deux stratégies
# --------------------------------------------------------------------------
def test_recursive_keeps_paragraphs_whole_where_fixed_mixes_them():
    text = f"{words('a', 6)}\n\n{words('b', 6)}"
    fixed = chunk_pages([page(text)], 8, 0, count_words, strategy="fixed")
    recursive = chunk_pages([page(text)], 8, 0, count_words, strategy="recursive")

    assert fixed[0].text == f"{words('a', 6)} b0 b1"  # coupe le 2e paragraphe
    assert [c.text for c in recursive] == [words("a", 6), words("b", 6)]


# --------------------------------------------------------------------------
# Validation des paramètres et cas limites
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "chunk_size, overlap",
    [(0, 0), (10, 10), (10, 15), (10, -1)],
)
def test_invalid_sizes_raise(chunk_size, overlap):
    with pytest.raises(ValueError):
        chunk_pages([page("a b c")], chunk_size, overlap, count_words)


def test_unknown_strategy_raises():
    with pytest.raises(ValueError, match="strategy"):
        chunk_pages([page("a b c")], 10, 0, count_words, strategy="semantic")


def test_no_pages_gives_no_chunks():
    assert chunk_pages([], 10, 2, count_words) == []


def test_chunk_is_immutable():
    chunk = chunk_pages([page("a b c")], 10, 0, count_words)[0]
    assert isinstance(chunk, Chunk)
    with pytest.raises(dataclasses.FrozenInstanceError):
        chunk.text = "modified"