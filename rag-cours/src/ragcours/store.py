"""Stockage des vecteurs et recherche des plus proches voisins (vector store).

Le store garde côte à côte une matrice de vecteurs (n, dim) et la liste des
n chunks correspondants : la ligne i de la matrice est le vecteur du chunk i.
Chercher, c'est calculer le score de la question contre toutes les lignes,
puis renvoyer les k meilleurs chunks. Les vecteurs étant normalisés, le score
est un produit scalaire, égal au cosinus.

La recherche est EXACTE (force brute) : pour ~1 000 chunks de dimension 384,
un produit matrice-vecteur prend une fraction de milliseconde. Un index
approximatif (FAISS HNSW, IVF) ne deviendrait utile qu'à partir de centaines
de milliers de vecteurs, et coûterait du rappel.

Sur disque, un index est un dossier de trois fichiers :
- vectors.npy   : la matrice (n, dim) en float32 ;
- chunks.jsonl  : un chunk par ligne, en JSON, dans le même ordre ;
- manifest.json : nom du modèle d'embedding, dimension, nombre de chunks.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from ragcours.chunking import Chunk

VECTORS_FILE = "vectors.npy"
CHUNKS_FILE = "chunks.jsonl"
MANIFEST_FILE = "manifest.json"


@dataclass(frozen=True)
class SearchResult:
    """Un résultat de recherche : le chunk trouvé, son score et son rang.

    'score' est la similarité cosinus (float Python) et 'rank' la position dans 
    les résultats (à partir de 1). Le rang est explicite pour faciliter les 
    métriques d'évaluation (MRR, Recall@k).
    """
    chunk: Chunk
    score: float
    rank: int


class VectorStore:
    """Index de vecteurs en mémoire, avec recherche exacte, filtre par cours et persistance.

    Maintient une matrice float32 (n, dim), la liste des chunks dans le même ordre, 
    et un set des IDs pour détecter les doublons. Le nom du modèle est stocké pour 
    s'assurer qu'on ne compare pas des vecteurs de modèles différents.
    """

    def __init__(self, dim: int, model_name: str) -> None:
        if dim < 1:
            raise ValueError(f"Dimension must be >= 1, got {dim}")
        self.dim = dim
        self.model_name = model_name
        self._vectors = np.zeros((0, dim), dtype=np.float32)
        self._chunks: list[Chunk] = []
        self._ids: set[str] = set()

    def __len__(self) -> int:
        """Renvoie le nombre de chunks dans le store."""
        return len(self._chunks)

    def add(self, chunks: Sequence[Chunk], vectors: np.ndarray) -> None:
        """Ajoute des chunks et leurs vecteurs, après avoir vérifié leur intégrité.

        Lève ValueError si la forme est incorrecte, si les vecteurs ne sont pas 
        normalisés, ou si des IDs sont en double (pour éviter les bugs silencieux).
        """
        vectors = np.asarray(vectors, dtype=np.float32)
        
        if vectors.ndim != 2 or vectors.shape[1] != self.dim:
            raise ValueError(f"Expected vectors of shape (n, {self.dim}), got {vectors.shape}")
        if len(chunks) != vectors.shape[0]:
            raise ValueError(f"Mismatch: {len(chunks)} chunks but {vectors.shape[0]} vectors")
        
        norms = np.linalg.norm(vectors, axis=1)
        if not np.allclose(norms, 1.0, atol=1e-3):
            raise ValueError("All vectors must be normalized (norm = 1)")
            
        ids = [c.chunk_id for c in chunks]
        if len(set(ids)) != len(ids) or self._ids.intersection(ids):
            raise ValueError("duplicate chunk_id found")

        self._vectors = np.vstack([self._vectors, vectors])
        self._chunks.extend(chunks)
        self._ids.update(ids)

    def search(
        self, query_vector: np.ndarray, k: int, course: str | None = None
    ) -> list[SearchResult]:
        """Renvoie les k chunks les plus proches de la question, triés par score.

        Utilise 'argpartition' (O(n)) pour isoler le top-k, puis 'lexsort' pour 
        les trier. Le filtre par cours s'applique avant la sélection du top-k.
        """
        query_vector = np.asarray(query_vector, dtype=np.float32)

        if k < 1:
            raise ValueError(f"k must be >= 1, got {k}")
        if query_vector.shape != (self.dim,):
            raise ValueError(f"Expected query vector shape ({self.dim},), got {query_vector.shape}")

        if course is None:
            candidates = np.arange(len(self), dtype=int)
        else:
            candidates = np.array(
                [i for i, c in enumerate(self._chunks) if c.course == course], dtype=int
            )

        if len(candidates) == 0:
            return []

        scores = self._vectors[candidates] @ query_vector
        k = min(k, len(candidates))

        # Sélection en O(n) puis tri
        top_k_idx = np.argpartition(-scores, k - 1)[:k]
        
        # Tri final (score décroissant, puis position d'origine croissante)
        sort_order = np.lexsort((candidates[top_k_idx], -scores[top_k_idx]))
        best_idx = top_k_idx[sort_order]

        return [
            SearchResult(
                chunk=self._chunks[candidates[idx]],
                score=float(scores[idx]),
                rank=rank,
            )
            for rank, idx in enumerate(best_idx, start=1)
        ]

    def save(self, directory: Path) -> None:
        """Écrit l'index sur disque (vectors.npy, chunks.jsonl, manifest.json)."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)

        np.save(directory / VECTORS_FILE, self._vectors)

        with open(directory / CHUNKS_FILE, "w", encoding="utf-8") as f:
            for chunk in self._chunks:
                f.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")

        manifest = {
            "model_name": self.model_name,
            "dim": self.dim,
            "n_chunks": len(self._chunks),
        }
        with open(directory / MANIFEST_FILE, "w", encoding="utf-8") as f:
            json.dump(manifest, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, directory: Path, expected_model: str | None = None) -> "VectorStore":
        """Relit un index sauvegardé et vérifie sa cohérence.

        Lève FileNotFoundError si le manifeste est absent, et ValueError si le 
        modèle ne correspond pas ou si les fichiers sont corrompus.
        """
        directory = Path(directory)
        manifest_path = directory / MANIFEST_FILE
        
        if not manifest_path.exists():
            raise FileNotFoundError(f"Manifest not found at {manifest_path}")

        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)

        if expected_model is not None and manifest["model_name"] != expected_model:
            raise ValueError(
                f"Index built with {manifest['model_name']}, expected {expected_model}"
            )

        vectors = np.load(directory / VECTORS_FILE)
        
        chunks = []
        with open(directory / CHUNKS_FILE, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    chunks.append(Chunk(**json.loads(line)))

        if not (len(vectors) == len(chunks) == manifest["n_chunks"]):
            raise ValueError("Corrupted index: chunk counts do not match manifest")

        store = cls(dim=manifest["dim"], model_name=manifest["model_name"])
        store.add(chunks, vectors)
        return store