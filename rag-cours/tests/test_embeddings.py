"""Tests des embeddings.

Aucun test ne télécharge de modèle ni n'appelle d'API : on injecte un faux
modèle sentence-transformers et un faux client OpenAI, qui enregistrent ce
qu'on leur envoie. On vérifie ainsi la logique qui est la nôtre (préfixe,
lots, ordre, normalisation, cache), pas celle des bibliothèques.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from ragcours.embeddings import (
    BGE_QUERY_PREFIX,
    CachedEmbedder,
    HashEmbedder,
    OpenAIEmbedder,
    SentenceTransformerEmbedder,
    check_chunk_size,
    l2_normalize,
)


# --------------------------------------------------------------------------
# Faux objets
# --------------------------------------------------------------------------
class FakeSentenceTransformer:
    """Imite SentenceTransformer : enregistre les textes reçus, renvoie des vecteurs non normalisés."""

    max_seq_length = 512

    def __init__(self, dim: int = 4):
        self.dim = dim
        self.calls: list[list[str]] = []

    def get_sentence_embedding_dimension(self) -> int:
        return self.dim

    def encode(self, texts, **kwargs):
        self.calls.append(list(texts))
        # Vecteur = (longueur du texte, 1, 1, ...) : déterministe, non normalisé.
        return np.array([[len(t)] + [1.0] * (self.dim - 1) for t in texts], dtype=np.float32)


class FakeOpenAIClient:
    """Imite openai.OpenAI : enregistre chaque lot et renvoie les données dans le désordre."""

    def __init__(self, dim: int = 1536):
        self.dim = dim
        self.batches: list[list[str]] = []
        self.embeddings = SimpleNamespace(create=self._create)

    def _create(self, model, input):
        self.batches.append(list(input))
        data = [
            SimpleNamespace(index=i, embedding=[float(len(text))] + [0.0] * (self.dim - 1))
            for i, text in enumerate(input)
        ]
        return SimpleNamespace(data=list(reversed(data)))  # ordre de réponse inversé


class CountingEmbedder(HashEmbedder):
    """HashEmbedder qui compte les textes réellement encodés."""

    def __init__(self, model_name: str = "counting"):
        super().__init__(dim=16, model_name=model_name)
        self.encoded: list[str] = []

    def embed_documents(self, texts):
        self.encoded.extend(texts)
        return super().embed_documents(texts)

    def embed_query(self, text):
        self.encoded.append(f"QUERY:{text}")
        # On appelle directement la méthode de HashEmbedder : passer par
        # self.embed_documents compterait la question une seconde fois.
        return HashEmbedder.embed_documents(self, [text])[0]


# --------------------------------------------------------------------------
# l2_normalize
# --------------------------------------------------------------------------
def test_l2_normalize_gives_unit_rows():
    vectors = l2_normalize(np.array([[3.0, 4.0], [1.0, 0.0]]))
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), [1.0, 1.0], rtol=1e-6)
    np.testing.assert_allclose(vectors[0], [0.6, 0.8], rtol=1e-6)


def test_l2_normalize_keeps_zero_rows_without_nan():
    vectors = l2_normalize(np.array([[0.0, 0.0], [2.0, 0.0]]))
    assert not np.isnan(vectors).any()
    np.testing.assert_array_equal(vectors[0], [0.0, 0.0])


def test_l2_normalize_returns_float32():
    assert l2_normalize(np.array([[1.0, 2.0]], dtype=np.float64)).dtype == np.float32


def test_dot_product_equals_cosine_after_normalization():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(2, 8))
    cosine = a @ b / (np.linalg.norm(a) * np.linalg.norm(b))
    na, nb = l2_normalize(np.stack([a, b]))
    assert na @ nb == pytest.approx(cosine, rel=1e-5)


# --------------------------------------------------------------------------
# HashEmbedder (encodeur factice utilisé par les briques suivantes)
# --------------------------------------------------------------------------
def test_hash_embedder_shape_dtype_and_norm():
    vectors = HashEmbedder(dim=32).embed_documents(["gradient descent", "policy gradient"])
    assert vectors.shape == (2, 32)
    assert vectors.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), [1.0, 1.0], rtol=1e-6)


def test_hash_embedder_is_deterministic():
    first = HashEmbedder().embed_query("Hoeffding inequality")
    second = HashEmbedder().embed_query("Hoeffding inequality")
    np.testing.assert_array_equal(first, second)


def test_hash_embedder_shared_words_are_closer():
    embedder = HashEmbedder(dim=256)
    query = embedder.embed_query("target network in DQN")
    related, unrelated = embedder.embed_documents(
        ["DQN uses a target network", "kernel density estimation bandwidth"]
    )
    assert query @ related > query @ unrelated


def test_empty_list_gives_empty_matrix():
    assert HashEmbedder(dim=8).embed_documents([]).shape == (0, 8)


# --------------------------------------------------------------------------
# SentenceTransformerEmbedder (avec faux modèle)
# --------------------------------------------------------------------------
def test_sentence_transformer_query_gets_prefix_documents_do_not():
    fake = FakeSentenceTransformer()
    embedder = SentenceTransformerEmbedder("bge", query_prefix=BGE_QUERY_PREFIX, model=fake)
    embedder.embed_documents(["a chunk"])
    embedder.embed_query("a question")
    assert fake.calls == [["a chunk"], [BGE_QUERY_PREFIX + "a question"]]


def test_sentence_transformer_metadata_and_output():
    fake = FakeSentenceTransformer(dim=4)
    embedder = SentenceTransformerEmbedder("bge", model=fake)
    assert embedder.dim == 4
    assert embedder.max_input_tokens == 510  # 512 - [CLS] - [SEP]
    vectors = embedder.embed_documents(["abc", "abcdef"])
    assert vectors.shape == (2, 4)
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), [1.0, 1.0], rtol=1e-6)
    assert embedder.embed_query("q").shape == (4,)


def test_sentence_transformer_accepts_new_dimension_method_name():
    # Versions récentes de sentence-transformers : get_embedding_dimension.
    class NewApiModel(FakeSentenceTransformer):
        def get_embedding_dimension(self) -> int:
            return 7

        def get_sentence_embedding_dimension(self) -> int:
            raise AssertionError("l'ancien nom ne doit pas être appelé")

    assert SentenceTransformerEmbedder("bge", model=NewApiModel()).dim == 7


def test_sentence_transformer_empty_list_does_not_call_model():
    fake = FakeSentenceTransformer()
    embedder = SentenceTransformerEmbedder("bge", model=fake)
    assert embedder.embed_documents([]).shape == (0, 4)
    assert fake.calls == []


# --------------------------------------------------------------------------
# OpenAIEmbedder (avec faux client)
# --------------------------------------------------------------------------
def test_openai_sends_batches_and_keeps_order():
    client = FakeOpenAIClient(dim=1536)
    embedder = OpenAIEmbedder("text-embedding-3-small", batch_size=2, client=client)
    texts = ["a", "bb", "ccc", "dddd", "eeeee"]
    vectors = embedder.embed_documents(texts)

    assert client.batches == [["a", "bb"], ["ccc", "dddd"], ["eeeee"]]
    assert vectors.shape == (5, 1536)
    # Le faux client répond dans le désordre : chaque ligne doit pourtant
    # correspondre à son texte (premier coefficient proportionnel à sa longueur).
    np.testing.assert_allclose(vectors[:, 0], [1.0] * 5, rtol=1e-6)


def test_openai_query_has_no_prefix():
    client = FakeOpenAIClient()
    embedder = OpenAIEmbedder("text-embedding-3-small", client=client)
    embedder.embed_query("what is a martingale")
    assert client.batches == [["what is a martingale"]]


def test_openai_unknown_model_raises():
    with pytest.raises(ValueError, match="Unknown OpenAI"):
        OpenAIEmbedder("text-embedding-ada-001", client=FakeOpenAIClient())


# --------------------------------------------------------------------------
# CachedEmbedder
# --------------------------------------------------------------------------
def test_cache_only_encodes_missing_texts(tmp_path):
    inner = CountingEmbedder()
    cached = CachedEmbedder(inner, tmp_path / "cache.sqlite")

    cached.embed_documents(["alpha", "beta"])
    cached.embed_documents(["beta", "gamma", "alpha"])

    assert inner.encoded == ["alpha", "beta", "gamma"]
    assert (cached.hits, cached.misses) == (2, 3)


def test_cache_returns_same_vectors_in_original_order(tmp_path):
    inner = CountingEmbedder()
    cached = CachedEmbedder(inner, tmp_path / "cache.sqlite")
    cached.embed_documents(["alpha", "beta"])

    mixed = cached.embed_documents(["gamma", "alpha", "beta"])
    expected = HashEmbedder(dim=16).embed_documents(["gamma", "alpha", "beta"])
    np.testing.assert_allclose(mixed, expected, rtol=1e-6)


def test_cache_persists_across_instances(tmp_path):
    path = tmp_path / "cache.sqlite"
    CachedEmbedder(CountingEmbedder(), path).embed_documents(["alpha"])

    second_inner = CountingEmbedder()
    CachedEmbedder(second_inner, path).embed_documents(["alpha"])
    assert second_inner.encoded == []


def test_cache_never_mixes_two_models(tmp_path):
    path = tmp_path / "cache.sqlite"
    CachedEmbedder(CountingEmbedder("model-a"), path).embed_documents(["alpha"])

    inner_b = CountingEmbedder("model-b")
    CachedEmbedder(inner_b, path).embed_documents(["alpha"])
    assert inner_b.encoded == ["alpha"]


def test_cache_separates_queries_from_documents(tmp_path):
    inner = CountingEmbedder()
    cached = CachedEmbedder(inner, tmp_path / "cache.sqlite")
    cached.embed_documents(["policy gradient"])
    cached.embed_query("policy gradient")
    cached.embed_query("policy gradient")

    assert inner.encoded == ["policy gradient", "QUERY:policy gradient"]


def test_cache_exposes_inner_metadata(tmp_path):
    cached = CachedEmbedder(HashEmbedder(dim=32, model_name="m"), tmp_path / "c.sqlite")
    assert (cached.model_name, cached.dim) == ("m", 32)


# --------------------------------------------------------------------------
# check_chunk_size
# --------------------------------------------------------------------------
def test_chunk_size_above_model_limit_raises():
    embedder = SentenceTransformerEmbedder("bge", model=FakeSentenceTransformer())
    with pytest.raises(ValueError, match="CHUNK_SIZE=512"):
        check_chunk_size(512, embedder)


def test_chunk_size_at_model_limit_is_accepted():
    embedder = SentenceTransformerEmbedder("bge", model=FakeSentenceTransformer())
    check_chunk_size(510, embedder)  # ne lève rien