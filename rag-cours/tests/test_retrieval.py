"""Tests du retriever dense.

On utilise le HashEmbedder (déterministe, sans modèle) et un vrai
VectorStore. Un « espion » enveloppe l'encodeur pour vérifier ce que le
retriever lui demande : la question doit passer par embed_query (qui ajoute
le préfixe), jamais par embed_documents.
"""

from types import SimpleNamespace

import pytest

from ragcours.chunking import Chunk
from ragcours.embeddings import HashEmbedder
from ragcours.retrieval import DenseRetriever, Retriever, load_dense_retriever
from ragcours.store import VectorStore

TEXTS = [
    ("rl", "the target network stabilizes deep Q learning updates"),
    ("rl", "a replay buffer stores transitions for off policy learning"),
    ("stat", "kernel ridge regression has a closed form solution"),
    ("stat", "Hoeffding inequality bounds the deviation of a sum of bounded variables"),
    ("optim", "stochastic gradient descent converges with a decreasing step size"),
]


class SpyEmbedder(HashEmbedder):
    """HashEmbedder qui enregistre les appels reçus."""

    def __init__(self, dim: int = 256, model_name: str = "hash-embedder"):
        super().__init__(dim=dim, model_name=model_name)
        self.query_calls: list[str] = []
        self.document_calls: list[list[str]] = []

    def embed_query(self, text):
        self.query_calls.append(text)
        return HashEmbedder.embed_documents(self, [text])[0]

    def embed_documents(self, texts):
        self.document_calls.append(list(texts))
        return HashEmbedder.embed_documents(self, texts)


def build_store(embedder) -> VectorStore:
    chunks = [
        Chunk(f"doc.pdf::{i:04d}", text, "doc.pdf", course, i + 1, i + 1, len(text.split()))
        for i, (course, text) in enumerate(TEXTS)
    ]
    vectors = HashEmbedder.embed_documents(embedder, [c.text for c in chunks])
    store = VectorStore(dim=embedder.dim, model_name=embedder.model_name)
    store.add(chunks, vectors)
    return store


# --------------------------------------------------------------------------
# Interface
# --------------------------------------------------------------------------
def test_dense_retriever_follows_the_retriever_interface():
    embedder = SpyEmbedder()
    retriever = DenseRetriever(embedder, build_store(embedder))
    assert isinstance(retriever, Retriever)
    assert retriever.name == "dense"


# --------------------------------------------------------------------------
# Recherche
# --------------------------------------------------------------------------
def test_retrieve_finds_the_relevant_chunk_first():
    embedder = SpyEmbedder()
    retriever = DenseRetriever(embedder, build_store(embedder))
    results = retriever.retrieve("why use a target network in deep Q learning", k=3)
    assert results[0].chunk.text == TEXTS[0][1]
    assert [r.rank for r in results] == [1, 2, 3]


def test_query_goes_through_embed_query_only():
    embedder = SpyEmbedder()
    retriever = DenseRetriever(embedder, build_store(embedder))
    embedder.document_calls.clear()

    retriever.retrieve("replay buffer", k=2)

    assert embedder.query_calls == ["replay buffer"]
    assert embedder.document_calls == []  # jamais d'encodage « document » d'une question


def test_course_filter_is_passed_to_the_store():
    embedder = SpyEmbedder()
    retriever = DenseRetriever(embedder, build_store(embedder))
    results = retriever.retrieve("deep Q learning target network", k=5, course="stat")
    assert len(results) == 2
    assert {r.chunk.course for r in results} == {"stat"}


@pytest.mark.parametrize("query", ["", "   ", "\n\t"])
def test_empty_query_raises(query):
    embedder = SpyEmbedder()
    retriever = DenseRetriever(embedder, build_store(embedder))
    with pytest.raises(ValueError, match="empty"):
        retriever.retrieve(query, k=3)
    assert embedder.query_calls == []  # on échoue avant d'encoder


def test_invalid_k_raises():
    embedder = SpyEmbedder()
    retriever = DenseRetriever(embedder, build_store(embedder))
    with pytest.raises(ValueError):
        retriever.retrieve("replay buffer", k=0)


# --------------------------------------------------------------------------
# Cohérence encodeur / index
# --------------------------------------------------------------------------
def test_model_mismatch_is_refused_at_construction():
    store = build_store(SpyEmbedder(model_name="BAAI/bge-small-en-v1.5"))
    other = SpyEmbedder(model_name="sentence-transformers/all-MiniLM-L6-v2")
    with pytest.raises(ValueError, match="all-MiniLM-L6-v2"):
        DenseRetriever(other, store)


def test_dimension_mismatch_is_refused_at_construction():
    store = build_store(SpyEmbedder(dim=256))
    with pytest.raises(ValueError, match="dim"):
        DenseRetriever(SpyEmbedder(dim=128), store)


# --------------------------------------------------------------------------
# Chargement depuis un index sauvegardé
# --------------------------------------------------------------------------
def test_load_dense_retriever_from_saved_index(tmp_path):
    embedder = SpyEmbedder()
    build_store(embedder).save(tmp_path / "index")
    settings = SimpleNamespace(index_dir=tmp_path / "index")

    retriever = load_dense_retriever(settings, embedder=embedder)

    assert len(retriever.store) == len(TEXTS)
    assert retriever.retrieve("closed form kernel ridge", k=1)[0].chunk.course == "stat"


def test_load_refuses_an_index_built_with_another_model(tmp_path):
    build_store(SpyEmbedder(model_name="model-a")).save(tmp_path / "index")
    settings = SimpleNamespace(index_dir=tmp_path / "index")
    with pytest.raises(ValueError, match="model-a"):
        load_dense_retriever(settings, embedder=SpyEmbedder(model_name="model-b"))


def test_load_without_index_raises(tmp_path):
    settings = SimpleNamespace(index_dir=tmp_path / "missing")
    with pytest.raises(FileNotFoundError):
        load_dense_retriever(settings, embedder=SpyEmbedder())