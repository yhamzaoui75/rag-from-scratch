"""Transformation des textes en vecteurs (embeddings).

Un embedding est un vecteur de dimension fixe (384 pour bge-small) tel que
deux textes de sens proche donnent des vecteurs proches. On encode chaque
chunk une seule fois, hors ligne, puis chaque question à la volée.
C'est le principe du bi-encodeur : question et documents sont encodés
séparément, ce qui permet de tout précalculer côté documents.

Ce module définit :
- 'Embedder' : l'interface commune (ce que le reste du code a le droit
  d'appeler) ;
- trois implémentations : 'SentenceTransformerEmbedder' (modèle local),
  'OpenAIEmbedder' (API) et 'HashEmbedder' (factice, pour les tests) ;
- 'CachedEmbedder' : une enveloppe qui mémorise les vecteurs sur disque ;
- 'make_embedder' : la fabrique qui choisit l'implémentation selon la
  configuration et vérifie que la taille des chunks tient dans le modèle.

Tous les vecteurs renvoyés sont en float32 et normalisés (norme 1) : la
similarité cosinus devient alors un simple produit scalaire.
"""

from __future__ import annotations

import hashlib
import re
import sqlite3
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np

# Instruction de requête recommandée par BAAI pour la recherche de passages
# avec les modèles bge-*-en-v1.5. Elle n'est ajoutée qu'aux questions,
# jamais aux documents.
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# Caractéristiques des modèles OpenAI d'embedding utilisables ici.
OPENAI_MODELS: dict[str, dict[str, int]] = {
    "text-embedding-3-small": {"dim": 1536, "max_input_tokens": 8191},
    "text-embedding-3-large": {"dim": 3072, "max_input_tokens": 8191},
}

DEFAULT_CACHE_PATH = Path("data/cache/embeddings.sqlite")


# --------------------------------------------------------------------------
# Interface commune
# --------------------------------------------------------------------------
class Embedder(Protocol):
    """Contrat que tout encodeur doit respecter.

    Définit les propriétés (nom du modèle, dimension, limite de tokens) et les 
    méthodes ('embed_documents' pour les passages, 'embed_query' pour les questions). 
    La séparation des deux méthodes gère l'asymétrie de certains modèles (ex: préfixe bge).
    """

    model_name: str
    dim: int
    max_input_tokens: int

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


# --------------------------------------------------------------------------
# Outil : normalisation
# --------------------------------------------------------------------------
def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """Ramène chaque ligne d'une matrice à une norme de 1.

    Indispensable pour que la similarité cosinus devienne un simple produit 
    scalaire (plus rapide). Les vecteurs nuls restent nuls pour éviter les NaN.
    """
    vectors = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    safe_norms = np.where(norms == 0, 1.0, norms)
    return (vectors / safe_norms).astype(np.float32)


# --------------------------------------------------------------------------
# Implémentation locale : sentence-transformers
# --------------------------------------------------------------------------
class SentenceTransformerEmbedder:
    """Encodeur local basé sur sentence-transformers (ex. bge-small).

    Utilise le CPU par défaut pour éviter les crashs MPS sur macOS et garantir 
    la reproductibilité. Le modèle est injectable pour les tests, et les imports 
    sont paresseux pour ne pas ralentir le chargement du module. Applique le 
    préfixe d'instruction uniquement aux questions (asymétrie de bge).
    """

    def __init__(
        self,
        model_name: str,
        query_prefix: str = "",
        batch_size: int = 32,
        device: str = "cpu",
        model: Any | None = None,
    ) -> None:
        if model is None:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(model_name, device=device)
        self._model = model
        self.model_name = model_name
        self.query_prefix = query_prefix
        self.batch_size = batch_size
        get_dimension = getattr(model, "get_embedding_dimension", None)
        if get_dimension is None:
            get_dimension = model.get_sentence_embedding_dimension
        self.dim = int(get_dimension())
        self.max_input_tokens = int(model.max_seq_length) - 2  # BGE utilise 2 tokens spéciaux ([CLS] et [SEP])

    def _encode(self, texts: Sequence[str]) -> np.ndarray:
        """Méthode interne partagée pour encoder une liste de textes.

        Renvoie une matrice float32 normalisée (n, dim). Gère le cas des listes 
        vides sans appeler le modèle, et désactive la barre de progression.
        """
        if len(texts) == 0:
            return np.zeros((0, self.dim), dtype=np.float32)
        vectors = self._model.encode(
            list(texts),
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return l2_normalize(vectors)

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        """Encode des passages (chunks) sans préfixe.

        Renvoie une matrice (n, dim) où la ligne i correspond au texte i.
        """
        return self._encode(texts)

    def embed_query(self, text: str) -> np.ndarray:
        """Encode une question avec le préfixe d'instruction.

        Le préfixe est crucial pour bge : l'oublier dégrade le retrieval sans 
        erreur. Renvoie un vecteur (dim,).
        """
        return self._encode([self.query_prefix + text])[0]


# --------------------------------------------------------------------------
# Implémentation API : OpenAI
# --------------------------------------------------------------------------
class OpenAIEmbedder:
    """Encodeur qui appelle l'API d'embeddings d'OpenAI.

    Modèle symétrique (aucun préfixe pour les questions). Compromis assumé : 
    meilleure qualité, mais coût financier, dépendance réseau et données 
    envoyées à un tiers. Les textes sont traités par lots pour éviter les timeouts.
    """

    def __init__(
        self,
        model_name: str = "text-embedding-3-small",
        api_key: str | None = None,
        batch_size: int = 100,
        client: Any | None = None,
    ) -> None:
        if model_name not in OPENAI_MODELS:
            raise ValueError(
                f"Unknown OpenAI embedding model {model_name!r}; "
                f"expected one of {sorted(OPENAI_MODELS)}"
            )
        if client is None:
            from openai import OpenAI

            client = OpenAI(api_key=api_key)
        self._client = client
        self.model_name = model_name
        self.batch_size = batch_size
        self.dim = OPENAI_MODELS[model_name]["dim"]
        self.max_input_tokens = OPENAI_MODELS[model_name]["max_input_tokens"]

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        """Encode des textes par lots via l'API et renvoie une matrice (n, dim).

        Trie les réponses par index pour garantir l'ordre. Les erreurs API 
        remontent immédiatement (principe du "fail fast").
        """
        if len(texts) == 0:
            return np.zeros((0, self.dim), dtype=np.float32)

        rows: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = list(texts[start : start + self.batch_size])
            response = self._client.embeddings.create(model=self.model_name, input=batch)
            ordered = sorted(response.data, key=lambda item: item.index)
            rows.extend(item.embedding for item in ordered)
        return l2_normalize(np.array(rows))

    def embed_query(self, text: str) -> np.ndarray:
        """Encode une question via l'API (sans préfixe).

        Réutilise 'embed_documents' pour n'avoir qu'un seul chemin de code.
        """
        return self.embed_documents([text])[0]


# --------------------------------------------------------------------------
# Implémentation factice : hachage de mots (tests, hors ligne)
# --------------------------------------------------------------------------
class HashEmbedder:
    """Encodeur factice déterministe pour les tests.

    Transforme un texte en un sac de mots hachés (via md5). Deux textes avec 
    des mots communs auront une similarité positive. Permet de tester le store 
    sans télécharger de modèle.
    """

    def __init__(self, dim: int = 64, model_name: str = "hash-embedder") -> None:
        self.dim = dim
        self.model_name = model_name
        self.max_input_tokens = 10_000

    def _vector(self, text: str) -> np.ndarray:
        """Construit le vecteur haché (non normalisé) d'un texte.

        Utilise md5 pour une reproductibilité parfaite sur toutes les machines.
        """
        vector = np.zeros(self.dim, dtype=np.float32)
        for word in re.findall(r"\w+", text.lower()):
            digest = hashlib.md5(word.encode("utf-8")).hexdigest()
            vector[int(digest, 16) % self.dim] += 1.0
        return vector

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        """Encode une liste de textes en une matrice (n, dim) normalisée."""
        if len(texts) == 0:
            return np.zeros((0, self.dim), dtype=np.float32)
        return l2_normalize(np.stack([self._vector(text) for text in texts]))

    def embed_query(self, text: str) -> np.ndarray:
        """Encode une question en un vecteur (dim,)."""
        return self.embed_documents([text])[0]


# --------------------------------------------------------------------------
# Cache disque
# --------------------------------------------------------------------------
class CachedEmbedder:
    """Enveloppe un encodeur et mémorise les vecteurs dans une base SQLite.

    Évite de recalculer un vecteur déjà calculé (ex: ré-indexation ou questions 
    d'évaluation). Utilise une clé sha256 (modèle + type + texte) pour ne jamais 
    mélanger un document et une question, ou deux modèles différents.
    """

    def __init__(self, inner: Embedder, cache_path: Path = DEFAULT_CACHE_PATH) -> None:
        self._inner = inner
        self.model_name = inner.model_name
        self.dim = inner.dim
        self.max_input_tokens = inner.max_input_tokens
        cache_path = Path(cache_path)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(cache_path)
        self._connection.execute(
            "CREATE TABLE IF NOT EXISTS embeddings (key TEXT PRIMARY KEY, vector BLOB NOT NULL)"
        )
        self.hits = 0
        self.misses = 0

    def _key(self, kind: str, text: str) -> str:
        """Calcule la clé de cache unique pour ce modèle, type et texte."""
        payload = f"{self.model_name}\x00{kind}\x00{text}".encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def _lookup(self, key: str) -> np.ndarray | None:
        """Récupère un vecteur en cache ou renvoie None."""
        row = self._connection.execute(
            "SELECT vector FROM embeddings WHERE key = ?", (key,)
        ).fetchone()
        if row is None:
            return None
        return np.frombuffer(row[0], dtype=np.float32).copy()

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        """Encode uniquement les textes absents du cache.

        Calcule les manquants en un seul lot, les enregistre en transaction, 
        puis renvoie la matrice finale dans l'ordre d'origine.
        """
        result = np.zeros((len(texts), self.dim), dtype=np.float32)
        missing_positions: list[int] = []
        for position, text in enumerate(texts):
            cached = self._lookup(self._key("document", text))
            if cached is None:
                missing_positions.append(position)
            else:
                result[position] = cached
        self.hits += len(texts) - len(missing_positions)
        self.misses += len(missing_positions)

        if missing_positions:
            missing_texts = [texts[position] for position in missing_positions]
            computed = self._inner.embed_documents(missing_texts)
            with self._connection:
                for position, text, vector in zip(missing_positions, missing_texts, computed):
                    result[position] = vector
                    self._connection.execute(
                        "INSERT OR REPLACE INTO embeddings (key, vector) VALUES (?, ?)",
                        (self._key("document", text), vector.astype(np.float32).tobytes()),
                    )
        return result

    def embed_query(self, text: str) -> np.ndarray:
        """Encode une question en passant par le cache.

        La clé inclut "query" pour ne pas confondre avec un document identique.
        """
        key = self._key("query", text)
        cached = self._lookup(key)
        if cached is not None:
            self.hits += 1
            return cached
        self.misses += 1
        vector = self._inner.embed_query(text)
        with self._connection:
            self._connection.execute(
                "INSERT OR REPLACE INTO embeddings (key, vector) VALUES (?, ?)",
                (key, vector.astype(np.float32).tobytes()),
            )
        return vector


# --------------------------------------------------------------------------
# Vérification et fabrique
# --------------------------------------------------------------------------
def check_chunk_size(chunk_size: int, embedder: Embedder) -> None:
    """Vérifie que la taille des chunks ne dépasse pas la limite du modèle.

    Lève une 'ValueError' sinon. C'est le garde-fou contre la troncature 
    silencieuse (le bug identifié à la brique 2).
    """
    if chunk_size > embedder.max_input_tokens:
        raise ValueError(
            f"CHUNK_SIZE={chunk_size} exceeds the {embedder.max_input_tokens} "
            f"input tokens of {embedder.model_name}: chunks would be silently truncated"
        )


def make_embedder(settings: Any, cache_path: Path | None = DEFAULT_CACHE_PATH) -> Embedder:
    """Fabrique l'encodeur selon la configuration et applique le cache.

    Choisit OpenAI ou sentence-transformers, applique le préfixe bge si 
    nécessaire, et valide la taille des chunks via 'check_chunk_size'.
    """
    model_name = settings.embedding_model
    embedder: Embedder
    if model_name.startswith("text-embedding-"):
        if not settings.openai_api_key:
            raise ValueError(f"OPENAI_API_KEY is required for {model_name}")
        embedder = OpenAIEmbedder(model_name, api_key=settings.openai_api_key)
    else:
        is_bge_v15 = "bge-" in model_name and model_name.endswith("v1.5")
        prefix = BGE_QUERY_PREFIX if is_bge_v15 else ""
        embedder = SentenceTransformerEmbedder(model_name, query_prefix=prefix)

    check_chunk_size(settings.chunk_size, embedder)
    if cache_path is not None:
        embedder = CachedEmbedder(embedder, cache_path)
    return embedder