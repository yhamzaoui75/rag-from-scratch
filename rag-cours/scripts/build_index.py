"""Point d'étape 1 : construit l'index complet du corpus et le sauvegarde.

Le script charge les PDF, les découpe, encode les chunks (via le cache),
remplit un VectorStore, le sauvegarde dans INDEX_DIR, le recharge pour
vérifier qu'il est identique, puis mesure la latence d'une recherche.
C'est la fin de la Partie 1 (indexation hors ligne).

Usage :
    uv run python scripts/build_index.py          # vrai modèle
    uv run python scripts/build_index.py --fake   # HashEmbedder, hors ligne
"""

import sys
import time

import numpy as np

from ragcours.chunking import chunk_pages, make_hf_token_counter
from ragcours.config import get_settings
from ragcours.embeddings import HashEmbedder, make_embedder
from ragcours.loader import load_directory
from ragcours.store import VectorStore

settings = get_settings()
if "--fake" in sys.argv:
    def count_tokens(text: str) -> int:
        return len(text.split())
    embedder = HashEmbedder(dim=384)
else:
    count_tokens = make_hf_token_counter(settings.embedding_model)
    embedder = make_embedder(settings)

# 1. Chargement, découpage, encodage
start = time.perf_counter()
pages = load_directory(settings.data_dir)
chunks = chunk_pages(pages, settings.chunk_size, settings.chunk_overlap, count_tokens)
vectors = embedder.embed_documents([chunk.text for chunk in chunks])
print(f"{len(pages)} pages -> {len(chunks)} chunks encodés en {time.perf_counter() - start:.1f} s")

# 2. Remplissage et sauvegarde
store = VectorStore(dim=embedder.dim, model_name=embedder.model_name)
store.add(chunks, vectors)
store.save(settings.index_dir)
size_mb = sum(f.stat().st_size for f in settings.index_dir.iterdir()) / 1e6
print(f"Index sauvegardé dans {settings.index_dir} ({size_mb:.1f} Mo, {len(store)} chunks)")

# 3. Rechargement : l'index relu doit donner exactement les mêmes résultats
loaded = VectorStore.load(settings.index_dir, expected_model=embedder.model_name)
query = embedder.embed_query("What is the convergence rate of stochastic gradient descent?")
same = [r.chunk.chunk_id for r in store.search(query, k=5)] == [r.chunk.chunk_id for r in loaded.search(query, k=5)]
print(f"Rechargement : {len(loaded)} chunks, résultats identiques : {same}")

# 4. Latence d'une recherche (encodage de la question exclu)
repetitions = 1000
start = time.perf_counter()
for _ in range(repetitions):
    loaded.search(query, k=5)
latency_ms = (time.perf_counter() - start) / repetitions * 1000
print(f"Recherche exacte top-5 sur {len(loaded)} chunks : {latency_ms:.3f} ms en moyenne")

# 5. Filtre par cours
courses = sorted({chunk.course for chunk in chunks})
print(f"Cours indexés : {courses}")
for course in courses:
    best = loaded.search(query, k=1, course=course)[0]
    print(f"  meilleur chunk du cours {course:24} : {best.score:.3f}  {best.chunk.source} p. {best.chunk.page_start}")