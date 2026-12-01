"""Tests de la brique 4 : vector store.

Les vecteurs sont construits à la main ou tirés au hasard (graine fixe) :
les scores attendus se calculent directement, sans modèle d'embedding.
Le dernier test branche le HashEmbedder de la brique 3 pour vérifier
l'enchaînement complet encodage → stockage → recherche.
"""

import json

import numpy as np
import pytest

from ragcours.chunking import Chunk
from ragcours.embeddings import HashEmbedder, l2_normalize
from ragcours.store import SearchResult, VectorStore


# --------------------------------------------------------------------------
# Aides
# --------------------------------------------------------------------------
def make_chunk(i: int, course: str = "stat", text: str | None = None) -> Chunk:
    return Chunk(
        chunk_id=f"doc.pdf::{i:04d}",
        text=text or f"chunk number {i}",
        source="doc.pdf",
        course=course,
        page_start=i + 1,
        page_end=i + 1,
        n_tokens=3,
    )


def unit(*values: float) -> np.ndarray:
    """Vecteur normalisé à partir de coordonnées quelconques."""
    return l2_normalize(np.array([values], dtype=np.float32))[0]


def random_store(n: int = 50, dim: int = 8, seed: int = 0) -> tuple[VectorStore, np.ndarray]:
    rng = np.random.default_rng(seed)
    vectors = l2_normalize(rng.normal(size=(n, dim)))
    store = VectorStore(dim=dim, model_name="test-model")
    store.add([make_chunk(i) for i in range(n)], vectors)
    return store, vectors


# --------------------------------------------------------------------------
# Construction et ajout
# --------------------------------------------------------------------------
def test_new_store_is_empty():
    store = VectorStore(dim=4, model_name="m")
    assert len(store) == 0
    assert (store.dim, store.model_name) == (4, "m")


def test_add_accumulates_chunks():
    store = VectorStore(dim=2, model_name="m")
    store.add([make_chunk(0)], np.array([unit(1, 0)]))
    store.add([make_chunk(1), make_chunk(2)], np.array([unit(0, 1), unit(1, 1)]))
    assert len(store) == 3


def test_add_rejects_wrong_dimension():
    store = VectorStore(dim=3, model_name="m")
    with pytest.raises(ValueError):
        store.add([make_chunk(0)], np.array([unit(1, 0)]))


def test_add_rejects_count_mismatch():
    store = VectorStore(dim=2, model_name="m")
    with pytest.raises(ValueError):
        store.add([make_chunk(0), make_chunk(1)], np.array([unit(1, 0)]))


def test_add_rejects_non_normalized_vectors():
    # Le store suppose des vecteurs de norme 1 (cosinus = produit scalaire) :
    # il refuse ceux qui ne le sont pas au lieu de renvoyer des scores faux.
    store = VectorStore(dim=2, model_name="m")
    with pytest.raises(ValueError, match="normalized"):
        store.add([make_chunk(0)], np.array([[3.0, 4.0]]))


def test_add_rejects_duplicate_ids_across_calls():
    store = VectorStore(dim=2, model_name="m")
    store.add([make_chunk(0)], np.array([unit(1, 0)]))
    with pytest.raises(ValueError, match="duplicate"):
        store.add([make_chunk(0)], np.array([unit(0, 1)]))


def test_add_rejects_duplicate_ids_in_one_call():
    store = VectorStore(dim=2, model_name="m")
    with pytest.raises(ValueError, match="duplicate"):
        store.add([make_chunk(0), make_chunk(0)], np.array([unit(1, 0), unit(0, 1)]))


# --------------------------------------------------------------------------
# Recherche
# --------------------------------------------------------------------------
def test_search_returns_best_chunks_with_dot_product_scores():
    store = VectorStore(dim=2, model_name="m")
    vectors = np.array([unit(1, 0), unit(0, 1), unit(1, 1)])
    store.add([make_chunk(0), make_chunk(1), make_chunk(2)], vectors)

    results = store.search(unit(1, 0.2), k=2)

    assert [r.chunk.chunk_id for r in results] == ["doc.pdf::0000", "doc.pdf::0002"]
    assert [r.rank for r in results] == [1, 2]
    expected = vectors[[0, 2]] @ unit(1, 0.2)
    np.testing.assert_allclose([r.score for r in results], expected, rtol=1e-5)
    assert all(isinstance(r, SearchResult) for r in results)


@pytest.mark.parametrize("k", [1, 3, 10, 49, 50])
def test_top_k_matches_a_full_sort(k):
    # argpartition (sélection partielle) doit donner exactement le même
    # résultat qu'un tri complet, pour toutes les valeurs de k.
    store, vectors = random_store(n=50)
    query = l2_normalize(np.random.default_rng(1).normal(size=(1, 8)))[0]
    expected = list(np.argsort(-(vectors @ query))[:k])

    results = store.search(query, k=k)
    assert [int(r.chunk.chunk_id.split("::")[1]) for r in results] == expected


def test_scores_are_sorted_in_decreasing_order():
    store, _ = random_store(n=30)
    query = l2_normalize(np.random.default_rng(2).normal(size=(1, 8)))[0]
    scores = [r.score for r in store.search(query, k=10)]
    assert scores == sorted(scores, reverse=True)


def test_k_larger_than_store_returns_everything():
    store, _ = random_store(n=5)
    query = l2_normalize(np.ones((1, 8)))[0]
    assert len(store.search(query, k=100)) == 5


def test_ties_are_broken_by_insertion_order():
    store = VectorStore(dim=2, model_name="m")
    same = unit(1, 1)
    store.add([make_chunk(i) for i in range(4)], np.array([same, same, same, same]))
    results = store.search(unit(1, 1), k=4)
    assert [r.chunk.chunk_id for r in results] == [f"doc.pdf::{i:04d}" for i in range(4)]


def test_empty_store_returns_no_result():
    assert VectorStore(dim=2, model_name="m").search(unit(1, 0), k=3) == []


def test_invalid_k_raises():
    store, _ = random_store(n=5)
    with pytest.raises(ValueError):
        store.search(l2_normalize(np.ones((1, 8)))[0], k=0)


def test_query_with_wrong_dimension_raises():
    store, _ = random_store(n=5, dim=8)
    with pytest.raises(ValueError):
        store.search(unit(1, 0), k=1)


# --------------------------------------------------------------------------
# Filtre par cours
# --------------------------------------------------------------------------
def make_two_course_store() -> VectorStore:
    # Les chunks "rl" sont les plus proches de la requête (1, 0).
    store = VectorStore(dim=2, model_name="m")
    chunks = [make_chunk(0, "rl"), make_chunk(1, "rl"), make_chunk(2, "stat"), make_chunk(3, "stat")]
    vectors = np.array([unit(1, 0), unit(1, 0.1), unit(0.2, 1), unit(0, 1)])
    store.add(chunks, vectors)
    return store


def test_course_filter_keeps_only_that_course():
    results = make_two_course_store().search(unit(1, 0), k=2, course="stat")
    assert [r.chunk.course for r in results] == ["stat", "stat"]


def test_course_filter_is_applied_before_top_k():
    # Filtrer APRÈS le top-2 donnerait 0 résultat (les 2 meilleurs sont "rl").
    # Filtrer AVANT garantit k résultats tant que le cours en contient assez.
    results = make_two_course_store().search(unit(1, 0), k=2, course="stat")
    assert len(results) == 2
    assert [r.rank for r in results] == [1, 2]


def test_unknown_course_returns_no_result():
    assert make_two_course_store().search(unit(1, 0), k=2, course="physics") == []


# --------------------------------------------------------------------------
# Sauvegarde et rechargement
# --------------------------------------------------------------------------
def test_save_then_load_gives_identical_results(tmp_path):
    store, _ = random_store(n=20)
    store.save(tmp_path / "index")
    loaded = VectorStore.load(tmp_path / "index")

    query = l2_normalize(np.random.default_rng(3).normal(size=(1, 8)))[0]
    before = [(r.chunk, round(r.score, 6)) for r in store.search(query, k=5)]
    after = [(r.chunk, round(r.score, 6)) for r in loaded.search(query, k=5)]
    assert before == after
    assert (loaded.dim, loaded.model_name, len(loaded)) == (8, "test-model", 20)


def test_save_writes_the_three_files(tmp_path):
    store, _ = random_store(n=3)
    store.save(tmp_path)
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest == {"model_name": "test-model", "dim": 8, "n_chunks": 3}
    assert np.load(tmp_path / "vectors.npy").dtype == np.float32
    assert len((tmp_path / "chunks.jsonl").read_text().splitlines()) == 3


def test_load_refuses_another_embedding_model(tmp_path):
    store, _ = random_store(n=3)
    store.save(tmp_path)
    with pytest.raises(ValueError, match="test-model"):
        VectorStore.load(tmp_path, expected_model="BAAI/bge-small-en-v1.5")


def test_load_missing_index_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        VectorStore.load(tmp_path / "nothing_here")


def test_load_detects_corrupted_index(tmp_path):
    store, _ = random_store(n=3)
    store.save(tmp_path)
    lines = (tmp_path / "chunks.jsonl").read_text().splitlines()
    (tmp_path / "chunks.jsonl").write_text("\n".join(lines[:2]) + "\n")  # une ligne perdue
    with pytest.raises(ValueError, match="Corrupted"):
        VectorStore.load(tmp_path)


# --------------------------------------------------------------------------
# Intégration avec un encodeur
# --------------------------------------------------------------------------
def test_end_to_end_with_hash_embedder():
    embedder = HashEmbedder(dim=256)
    texts = [
        "the target network stabilizes deep Q learning",
        "kernel ridge regression closed form solution",
        "stochastic gradient descent step size schedule",
    ]
    chunks = [make_chunk(i, text=t) for i, t in enumerate(texts)]
    store = VectorStore(dim=embedder.dim, model_name=embedder.model_name)
    store.add(chunks, embedder.embed_documents(texts))

    best = store.search(embedder.embed_query("why a target network in Q learning"), k=1)[0]
    assert best.chunk.text == texts[0]