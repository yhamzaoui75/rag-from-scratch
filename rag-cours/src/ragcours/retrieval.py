"""Retrieval : retrouver les chunks utiles pour une question.

Un retriever prend une question en texte et renvoie les k chunks les plus
pertinents. Ce module définit :
- 'Retriever' : l'interface commune. Le retriever dense ci-dessous est le
  premier ; BM25 (brique 12), la recherche hybride (brique 13) et le
  reranker (brique 14) l'implémenteront à leur tour. Le pipeline et
  l'évaluation ne connaîtront que cette interface : comparer deux méthodes
  reviendra à changer un argument.
- 'DenseRetriever' : encode la question avec l'encodeur, puis cherche dans le
  vector store (recherche exacte, brique 4).
- 'load_dense_retriever' : assemble un retriever prêt à l'emploi à partir de
  la configuration, en vérifiant que l'index a été construit avec le même
  modèle que celui qui encodera les questions.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from ragcours.embeddings import Embedder, make_embedder
from ragcours.store import SearchResult, VectorStore


@runtime_checkable
class Retriever(Protocol):
    """Ce que tout retriever doit fournir : un nom et une méthode retrieve.

    'name' identifie la méthode ("dense", plus tard "bm25", "hybrid"…). 
    'retrieve' renvoie une liste de 'SearchResult' triée, avec des rangs à partir 
    de 1. Toutes les méthodes renvoient le même type pour permettre la fusion 
    et la comparaison.
    """

    name: str

    def retrieve(
        self, query: str, k: int, course: str | None = None
    ) -> list[SearchResult]: ...


class DenseRetriever:
    """Retriever dense : encode la question en vecteur, puis cherche dans le store.

    Vérifie dès la construction que l'encodeur et le store utilisent le même 
    modèle et la même dimension, pour éviter les erreurs silencieuses (produit 
    scalaire entre vecteurs de modèles différents).
    """

    name = "dense"

    def __init__(self, embedder: Embedder, store: VectorStore) -> None:
        if embedder.model_name != store.model_name:
            raise ValueError(
                f"Embedder model '{embedder.model_name}' does not match "
                f"store model '{store.model_name}'"
            )
        if embedder.dim != store.dim:
            raise ValueError(
                f"Embedder dim {embedder.dim} does not match store dim {store.dim}"
            )
        self.embedder = embedder
        self.store = store

    def retrieve(
        self, query: str, k: int, course: str | None = None
    ) -> list[SearchResult]:
        """Encode la question et renvoie les k chunks les plus proches.

        Lève ValueError si la question est vide ou ne contient que des espaces, 
        avant tout encodage (pour éviter un vecteur sans signification). 
        La validation de k et le filtre par cours sont délégués au store.
        """
        if not query.strip():
            raise ValueError("Query is empty")
        vector = self.embedder.embed_query(query)
        return self.store.search(vector, k=k, course=course)


def load_dense_retriever(settings: Any, embedder: Embedder | None = None) -> DenseRetriever:
    """Construit un retriever dense à partir de la configuration et de l'index.

    Charge l'index avec 'expected_model=embedder.model_name', ce qui rend 
    systématique la protection contre les mauvais modèles. Lève FileNotFoundError 
    si l'index n'existe pas, et ValueError s'il a été construit avec un autre modèle.
    """
    if embedder is None:
        embedder = make_embedder(settings)
    store = VectorStore.load(settings.index_dir, expected_model=embedder.model_name)
    return DenseRetriever(embedder, store)