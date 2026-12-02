"""Pose une question à tes cours : recherche des passages, puis réponse citée par le LLM.

Le script permet de s'assurer que : le retriever trouve les k passages
les plus proches, que le LLM rédige une réponse en ne s'appuyant que sur eux et
en les citant [n], puis que le script affiche la réponse, les sources citées
(fichier, page du PDF et, s'il diffère, le numéro imprimé sur la page), les
citations invalides, la consommation et le coût. Outil, sans test.

Usage :
    uv run python scripts/ask.py "Why does DQN use a target network?"
    uv run python scripts/ask.py "What is a kernel?" --course statistical_learning --show-context
    uv run python scripts/ask.py "What is a kernel?" --provider openai --model gpt-4.1-mini
"""

import argparse
import os
import time
from pathlib import Path

import pymupdf
from dotenv import load_dotenv

from ragcours.config import load_settings
from ragcours.embeddings import HashEmbedder
from ragcours.generate import generate_answer
from ragcours.llm import estimate_cost, make_llm_client
from ragcours.prompts import page_range
from ragcours.retrieval import load_dense_retriever


def printed_label(data_dir: Path, course: str, source: str, page: int) -> str | None:
    """Numéro imprimé sur une page (défini dans le PDF), ou None s'il n'y en a pas."""
    path = data_dir / course / source
    if not path.exists():
        path = data_dir / source
    if not path.exists():
        return None
    with pymupdf.open(path) as document:
        label = document[page - 1].get_label()
    return label or None


def describe_pages(data_dir: Path, course: str, source: str, start: int, end: int) -> str:
    """« p. 19 » ou, si le numéro imprimé diffère, « p. 19 (imprimé : 18) »."""
    text = page_range(start, end)
    first, last = printed_label(data_dir, course, source, start), printed_label(data_dir, course, source, end)
    if first and (first != str(start) or last != str(end)):
        printed = first if start == end else f"{first}-{last}"
        text += f" (imprimé : {printed})"
    return text


parser = argparse.ArgumentParser(description="Question-réponse sur les cours, avec citations.")
parser.add_argument("question")
parser.add_argument("--k", type=int, default=None, help="nombre de passages (défaut : TOP_K)")
parser.add_argument("--course", default=None, help="restreindre à un cours")
parser.add_argument("--provider", choices=["openai", "ollama"], default=None)
parser.add_argument("--model", default=None)
parser.add_argument("--show-context", action="store_true", help="afficher les passages envoyés au LLM")
parser.add_argument("--fake", action="store_true", help="HashEmbedder (index construit en --fake)")
args = parser.parse_args()

load_dotenv()
env = dict(os.environ)
if args.provider:
    env["LLM_PROVIDER"] = args.provider
    env.pop("LLM_BASE_URL", None)
if args.model:
    env["LLM_MODEL"] = args.model
settings = load_settings(env)

retriever = load_dense_retriever(settings, embedder=HashEmbedder(dim=384) if args.fake else None)
llm = make_llm_client(settings)
k = args.k or settings.top_k

start = time.perf_counter()
results = retriever.retrieve(args.question, k=k, course=args.course)
retrieval_s = time.perf_counter() - start
answer = generate_answer(args.question, results, llm)

print(f"Q : {args.question}\n")
if args.show_context:
    print("Passages envoyés au LLM :")
    for number, result in enumerate(results, start=1):
        chunk = result.chunk
        preview = " ".join(chunk.text.split())[:200]
        print(f"  [{number}] {result.score:.3f}  {chunk.source} {page_range(chunk.page_start, chunk.page_end)} | {preview}")
    print()

print(answer.text, "\n")
if answer.refused:
    print("→ Refus : les passages ne contiennent pas la réponse.")
else:
    print("Sources citées :")
    for citation in answer.citations:
        pages = describe_pages(settings.data_dir, citation.course, citation.source, citation.page_start, citation.page_end)
        print(f"  [{citation.number}] {citation.source}, {pages}")
    if not answer.citations:
        print("  aucune : réponse sans citation, à vérifier")
    if answer.invalid_citations:
        print(f"  ATTENTION : citations vers des passages inexistants : {answer.invalid_citations}")

if answer.completion is not None:
    c = answer.completion
    cost = estimate_cost(c.model, c.tokens_in, c.tokens_out)
    cost_label = "gratuit (local)" if c.provider == "ollama" else (f"{cost:.5f} $" if cost is not None else "prix inconnu")
    print(
        f"\n[{c.provider} {c.model} | recherche {retrieval_s * 1000:.0f} ms, génération {c.latency_s:.1f} s | "
        f"{c.tokens_in} + {c.tokens_out} tokens | {cost_label} | arrêt : {c.finish_reason}]"
    )