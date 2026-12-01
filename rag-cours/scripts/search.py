"""Interroge l'index en ligne de commande : les k chunks les plus proches d'une question.

C'est le premier outil « utilisateur » du projet : il charge le retriever
(encodeur + index, avec vérification du modèle) et affiche, pour une
question, les k chunks retrouvés avec leur score, leur fichier, leurs pages
et le début de leur texte. Il sert à explorer le comportement du retrieval
avant d'y brancher un LLM. Outil, sans test.

Usage :
    uv run python scripts/search.py "Why does DQN use a target network?"
    uv run python scripts/search.py "What is a kernel?" --k 3 --course statistical_learning
    (ajouter --fake pour interroger un index construit avec build_index.py --fake)
"""

import argparse

from ragcours.config import get_settings
from ragcours.embeddings import HashEmbedder
from ragcours.retrieval import load_dense_retriever

parser = argparse.ArgumentParser(description="Recherche dense dans l'index des cours.")
parser.add_argument("question", help="la question, entre guillemets")
parser.add_argument("--k", type=int, default=None, help="nombre de résultats (défaut : TOP_K du .env)")
parser.add_argument("--course", default=None, help="restreindre à un cours (nom du sous-dossier)")
parser.add_argument("--fake", action="store_true", help="utiliser HashEmbedder (index construit en --fake)")
args = parser.parse_args()

settings = get_settings()
embedder = HashEmbedder(dim=384) if args.fake else None
retriever = load_dense_retriever(settings, embedder=embedder)
k = args.k or settings.top_k

results = retriever.retrieve(args.question, k=k, course=args.course)
scope = f" (cours : {args.course})" if args.course else ""
print(f"Q : {args.question}{scope}\n{len(retriever.store)} chunks dans l'index, top-{k} :\n")
for result in results:
    chunk = result.chunk
    pages = f"p. {chunk.page_start}" if chunk.page_start == chunk.page_end else f"p. {chunk.page_start}-{chunk.page_end}"
    preview = " ".join(chunk.text.split())[:160]
    print(f"{result.rank}. {result.score:.3f}  {chunk.source} {pages}  [{chunk.course}]")
    print(f"   {preview}\n")
if not results:
    print("Aucun résultat (cours inconnu ?)")