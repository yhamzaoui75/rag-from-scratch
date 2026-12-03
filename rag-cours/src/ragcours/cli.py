"""Interface en ligne de commande du projet : 'python -m ragcours <commande>'.

Trois commandes :
- index : construit l'index de tout le corpus (data/raw → data/index) ;
- ask   : pose une question, affiche la réponse citée et l'enregistre dans
          le journal (logs/queries.jsonl) ;
- stats : résume le journal (nombre de questions, taux de refus, citations
          manquantes ou invalides, latence, coût).

Exemples :
    uv run python -m ragcours index
    uv run python -m ragcours ask "Why does DQN use a target network?"
    uv run python -m ragcours ask "What is a kernel?" --course statistical_learning --show-context
    uv run python -m ragcours ask "What is a kernel?" --provider openai --model gpt-4.1-mini
    uv run python -m ragcours stats

C'est de l'infrastructure : toute la logique est dans pipeline.py, ce module
ne fait que lire les arguments et afficher.
"""

from __future__ import annotations

import argparse
import os
import time
from collections.abc import Sequence
from pathlib import Path

import pymupdf
from dotenv import load_dotenv

from ragcours.config import Settings, load_settings
from ragcours.pipeline import DEFAULT_LOG_PATH, build_index, build_pipeline, read_jsonl, summarize_log
from ragcours.prompts import page_range


def settings_with_overrides(provider: str | None = None, model: str | None = None) -> Settings:
    """Lit le .env et l'environnement, en remplaçant éventuellement fournisseur et modèle.

    Elle prend un fournisseur et un modèle optionnels (venus de la ligne de
    commande) et renvoie un Settings validé. Quand le fournisseur change, on
    retire LLM_BASE_URL pour ne pas garder l'URL de l'autre fournisseur.

    Notes:
        - 'load_dotenv()' ne remplace pas une variable déjà définie dans le
          terminal.
    """
    load_dotenv()
    env = dict(os.environ)
    if provider:
        env["LLM_PROVIDER"] = provider
        env.pop("LLM_BASE_URL", None)
    if model:
        env["LLM_MODEL"] = model
    return load_settings(env)


def printed_label(data_dir: Path, course: str, source: str, page: int) -> str | None:
    """Numéro imprimé sur une page (défini dans le PDF), ou None s'il est absent.

    Elle cherche le PDF dans le sous-dossier du cours, puis à la racine de
    data/raw, et lit le numéro de page défini dans le fichier. Sert seulement
    à l'affichage : l'index et l'évaluation utilisent le numéro du fichier.

    Notes:
        - 'page.get_label()' de PyMuPDF ; numérotation Python à partir de 0.
    """
    path = data_dir / course / source
    if not path.exists():
        path = data_dir / source
    if not path.exists():
        return None
    with pymupdf.open(path) as document:
        return document[page - 1].get_label() or None


def describe_pages(data_dir: Path, course: str, source: str, start: int, end: int) -> str:
    """Étiquette de pages pour l'affichage : « p. 19 » ou « p. 19 (imprimé : 18) ».

    Elle ajoute le numéro imprimé seulement s'il diffère du numéro du fichier,
    pour qu'un lecteur retrouve la page en feuilletant le polycopié.

    Notes:
        - Réutilise page_range de prompts.py : même format que dans le prompt.
    """
    text = page_range(start, end)
    first = printed_label(data_dir, course, source, start)
    last = printed_label(data_dir, course, source, end)
    if first and (first != str(start) or last != str(end)):
        text += f" (imprimé : {first if start == end else f'{first}-{last}'})"
    return text


def command_index(args: argparse.Namespace) -> int:
    """Construit l'index complet et affiche sa taille et sa durée."""
    settings = settings_with_overrides()
    start = time.perf_counter()
    store = build_index(settings)
    print(f"{len(store)} chunks indexés dans {settings.index_dir} en {time.perf_counter() - start:.1f} s "
          f"(modèle : {store.model_name})")
    return 0


def command_ask(args: argparse.Namespace) -> int:
    """Pose une question au pipeline et affiche la réponse, les sources et le coût."""
    settings = settings_with_overrides(args.provider, args.model)
    log_path = None if args.no_log else Path(args.log)
    pipeline = build_pipeline(settings, log_path=log_path)
    result = pipeline.answer(args.question, course=args.course, k=args.k)
    answer = result.answer

    print(f"Q : {args.question}\n")
    if args.show_context:
        print("Passages envoyés au LLM :")
        for number, retrieved in enumerate(answer.results, start=1):
            chunk = retrieved.chunk
            preview = " ".join(chunk.text.split())[:200]
            print(f"  [{number}] {retrieved.score:.3f}  {chunk.source} {page_range(chunk.page_start, chunk.page_end)} | {preview}")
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

    completion = answer.completion
    model_label = f"{completion.provider} {completion.model}" if completion else "LLM non appelé"
    print(f"\n[{model_label} | {result.retriever_name}, k={result.k} | recherche {result.retrieval_s * 1000:.0f} ms, "
          f"total {result.total_s:.1f} s]")
    if log_path is not None:
        print(f"[journalisé dans {log_path}]")
    return 0


def command_stats(args: argparse.Namespace) -> int:
    """Affiche le résumé du journal des questions."""
    records = read_jsonl(Path(args.log))
    summary = summarize_log(records)
    if summary["n_queries"] == 0:
        print(f"Journal vide ou absent : {args.log}")
        return 1
    print(f"Journal : {args.log}")
    print(f"  questions                    : {summary['n_queries']}")
    print(f"  taux de refus                : {summary['refusal_rate']:.0%}")
    print(f"  réponses sans citation       : {summary['no_citation_rate']:.0%} (parmi les réponses non refusées)")
    print(f"  réponses à citation invalide : {summary['invalid_citation_rate']:.0%}")
    print(f"  durée moyenne                : {summary['mean_total_s']:.1f} s")
    print(f"  coût total                   : {summary['total_cost_usd']:.4f} $"
          + (f" ({summary['unknown_cost_queries']} question(s) à prix inconnu)" if summary["unknown_cost_queries"] else ""))
    print(f"  modèles                      : {', '.join(summary['models']) or '-'}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Déclare les trois commandes et leurs options."""
    parser = argparse.ArgumentParser(prog="ragcours", description="RAG sur les cours de master.")
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("index", help="construire l'index du corpus").set_defaults(handler=command_index)

    ask = commands.add_parser("ask", help="poser une question")
    ask.add_argument("question")
    ask.add_argument("--course", default=None, help="restreindre à un cours (nom du sous-dossier)")
    ask.add_argument("--k", type=int, default=None, help="nombre de passages (défaut : TOP_K)")
    ask.add_argument("--provider", choices=["openai", "ollama"], default=None)
    ask.add_argument("--model", default=None)
    ask.add_argument("--show-context", action="store_true", help="afficher les passages envoyés au LLM")
    ask.add_argument("--log", default=str(DEFAULT_LOG_PATH), help="fichier journal JSONL")
    ask.add_argument("--no-log", action="store_true", help="ne pas journaliser cette question")
    ask.set_defaults(handler=command_ask)

    stats = commands.add_parser("stats", help="résumer le journal")
    stats.add_argument("--log", default=str(DEFAULT_LOG_PATH))
    stats.set_defaults(handler=command_stats)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Point d'entrée : lit les arguments et lance la commande demandée."""
    args = build_parser().parse_args(argv)
    return args.handler(args)