"""Vérification des embeddings : encode tout le corpus et contrôle le résultat.

Le script charge les PDF, les découpe avec les paramètres du .env, encode
tous les chunks (en mesurant le temps), relance l'encodage pour vérifier que
le cache sert, mesure la similarité moyenne entre chunks au hasard, puis
affiche les 3 chunks les plus proches de quelques questions de contrôle.
Outil de diagnostic, sans test.

Usage :
    uv run python scripts/embed_check.py          # vrai modèle (téléchargement au 1er lancement)
    uv run python scripts/embed_check.py --fake   # HashEmbedder + compteur de mots, hors ligne
"""

import sys
import time

import numpy as np

from ragcours.chunking import chunk_pages, make_hf_token_counter
from ragcours.config import get_settings
from ragcours.embeddings import HashEmbedder, make_embedder
from ragcours.loader import load_directory

# Une question par cours : modifie-les pour qu'elles portent sur des passages
# que tu connais, c'est toi qui juges si les résultats sont pertinents.
CONTROL_QUESTIONS = [
    "What assumptions does a loss function need to satisfy?",
    "What are the assumptions of Hoeffding's inequality?",
    "Why do we need a replay buffer in off-policy algorithms?",
    "What are the two tasks on which BERT models are trained?",
]

settings = get_settings()
fake = "--fake" in sys.argv

# 1. Chargement et découpage
if fake:
    def count_tokens(text: str) -> int:
        return len(text.split())
    embedder = HashEmbedder(dim=384)
else:
    # Les chunks se mesurent avec le tokenizer du modèle d'embedding. Pour un
    # modèle OpenAI (pas de tokenizer Hugging Face), on garde celui de bge :
    # 256 tokens bge restent très loin de la limite de 8 191 d'OpenAI.
    is_openai = settings.embedding_model.startswith("text-embedding-")
    counter_model = "BAAI/bge-small-en-v1.5" if is_openai else settings.embedding_model
    count_tokens = make_hf_token_counter(counter_model)
    embedder = make_embedder(settings)  # vérifie aussi CHUNK_SIZE <= limite du modèle

pages = load_directory(settings.data_dir)
chunks = chunk_pages(pages, settings.chunk_size, settings.chunk_overlap, count_tokens)
texts = [chunk.text for chunk in chunks]
print(f"Modèle : {embedder.model_name} | dim = {embedder.dim} | max = {embedder.max_input_tokens} tokens")
print(f"{len(pages)} pages -> {len(chunks)} chunks (taille {settings.chunk_size}, overlap {settings.chunk_overlap})\n")

# 2. Encodage complet, puis second passage pour vérifier le cache
start = time.perf_counter()
vectors = embedder.embed_documents(texts)
first_duration = time.perf_counter() - start

start = time.perf_counter()
embedder.embed_documents(texts)
second_duration = time.perf_counter() - start

print(f"Matrice : {vectors.shape}, {vectors.dtype}, {vectors.nbytes / 1e6:.1f} Mo")
print(f"Normes : min {np.linalg.norm(vectors, axis=1).min():.4f}, max {np.linalg.norm(vectors, axis=1).max():.4f}")
print(f"1er encodage : {first_duration:.1f} s | 2e encodage : {second_duration:.2f} s")
if hasattr(embedder, "hits"):
    print(f"Cache : {embedder.hits} lectures, {embedder.misses} calculs")

# 3. Similarité moyenne entre deux chunks pris au hasard
rng = np.random.default_rng(0)
left = rng.integers(0, len(chunks), size=2000)
right = rng.integers(0, len(chunks), size=2000)
different = left != right
random_similarities = np.sum(vectors[left[different]] * vectors[right[different]], axis=1)
print(f"Cosinus entre chunks au hasard : moyenne {random_similarities.mean():.3f}, "
      f"5e-95e centiles [{np.percentile(random_similarities, 5):.3f}, {np.percentile(random_similarities, 95):.3f}]\n")

# 4. Questions de contrôle : les 3 chunks les plus proches
for question in CONTROL_QUESTIONS:
    scores = vectors @ embedder.embed_query(question)
    best = np.argsort(-scores)[:3]
    print(f"Q : {question}")
    for rank, index in enumerate(best, start=1):
        chunk = chunks[index]
        pages_label = f"p. {chunk.page_start}" if chunk.page_start == chunk.page_end else f"p. {chunk.page_start}-{chunk.page_end}"
        preview = " ".join(chunk.text.split())[:90]
        print(f"  {rank}. {scores[index]:.3f}  {chunk.source} {pages_label}  | {preview}")
    print()