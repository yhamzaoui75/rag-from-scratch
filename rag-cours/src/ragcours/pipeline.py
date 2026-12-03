"""Le pipeline RAG complet : indexation hors ligne, puis question → passages → réponse citée.

Ce module assemble :
- 'build_index' (hors ligne) : PDF → pages → chunks → vecteurs → index sauvegardé ;
- 'RAGPipeline.answer' (en ligne) : retrieval, génération, mesure des durées
  et journalisation de chaque question ;
- 'to_log_record' : ce qu'on écrit dans le journal, une ligne JSON par
  question (format JSONL) ;
- 'summarize_log' : indicateurs tirés du journal (refus, citations, durée,
  coût) ;
- 'build_pipeline' : assemble un pipeline prêt à l'emploi depuis la
  configuration.

Le pipeline reçoit ses composants (retriever, LLM) au lieu de les créer lui-
même : c'est l'injection de dépendances. Les tests passent de faux
composants, et la Partie 4 comparera BM25, hybride et reranker en changeant
seulement le retriever passé au pipeline.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ragcours.chunking import chunk_pages, make_hf_token_counter
from ragcours.embeddings import make_embedder
from ragcours.generate import GeneratedAnswer, generate_answer
from ragcours.llm import estimate_cost, make_llm_client
from ragcours.loader import load_directory
from ragcours.retrieval import DenseRetriever, Retriever
from ragcours.store import VectorStore

DEFAULT_LOG_PATH = Path("logs/queries.jsonl")


@dataclass(frozen=True)
class PipelineResult:
    """Résultat d'une question : la réponse générée et le contexte de son exécution.

    'answer' est le GeneratedAnswer de la brique 7 (texte, refus, citations,
    passages, réponse brute du LLM). 'retriever_name', 'k' et 'course' disent
    comment les passages ont été cherchés, 'retrieval_s' et 'total_s' mesurent
    les durées, 'timestamp' date la question (ISO 8601, UTC). Ces métadonnées
    permettent de comparer deux configurations sur les mêmes questions.
    """

    answer: GeneratedAnswer
    retriever_name: str
    k: int
    course: str | None
    retrieval_s: float
    total_s: float
    timestamp: str


class RAGPipeline:
    """Enchaîne retrieval et génération, mesure les durées et journalise chaque question.

    Il prend un retriever (toute classe respectant l'interface Retriever), un
    client LLM, le nombre k de passages par défaut, un chemin de journal (None
    pour ne rien écrire) et la longueur maximale des réponses. Il refuse
    k < 1 dès la construction. C'est l'objet qu'utilisent l'interface en ligne
    de commande et, à la Partie 3, le script d'évaluation.
    """

    def __init__(
        self,
        retriever: Retriever,
        llm: Any,
        k: int = 5,
        log_path: Path | None = None,
        max_tokens: int = 512,
    ) -> None:
        if k < 1:
            raise ValueError(f"k must be >= 1, got {k}")
        self.retriever = retriever
        self.llm = llm
        self.k = k
        self.max_tokens = max_tokens
        self.log_path = Path(log_path) if log_path is not None else None

    def answer(self, question: str, course: str | None = None, k: int | None = None) -> PipelineResult:
        """Répond à une question : cherche les passages, fait rédiger la réponse, journalise.

        Elle prend une question, un cours optionnel (filtre) et un k optionnel
        (sinon celui du pipeline), et renvoie un PipelineResult. Elle lève
        'ValueError' (message contenant "k") si k < 1. Elle date la question en
        UTC, mesure la durée du retrieval seul puis la durée totale, appelle
        'generate_answer', et, si un journal est configuré, y ajoute une ligne
        avec 'append_jsonl(self.log_path, to_log_record(résultat))'. Mesurer le
        retrieval à part permet de savoir, quand une réponse est lente, si le
        temps part dans la recherche ou dans le LLM.
        """
        k = self.k if k is None else k
        if k < 1:
            raise ValueError(f"k must be >= 1, got {k}")

        timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")

        retrieval_start = time.perf_counter()
        results = self.retriever.retrieve(question, k=k, course=course)
        retrieval_s = time.perf_counter() - retrieval_start

        answer = generate_answer(question, results, self.llm, max_tokens=self.max_tokens)
        total_s = time.perf_counter() - retrieval_start

        result = PipelineResult(
            answer=answer,
            retriever_name=self.retriever.name,
            k=k,
            course=course,
            retrieval_s=retrieval_s,
            total_s=total_s,
            timestamp=timestamp,
        )

        if self.log_path is not None:
            append_jsonl(self.log_path, to_log_record(result))

        return result


def to_log_record(result: PipelineResult) -> dict[str, Any]:
    """Transforme un résultat en dictionnaire sérialisable en JSON, pour le journal.

    Elle prend un PipelineResult et renvoie un dictionnaire plat contenant ce
    qu'il faut pour déboguer et évaluer une question : la question, le cours,
    le retriever et k ; les passages récupérés (rang, chunk_id, source, pages,
    score arrondi à 4 décimales) SANS leur texte ; la réponse, le refus, les
    citations (numéro, source, pages) et les citations invalides ; le
    fournisseur, le modèle, les tokens, le coût, la raison d'arrêt ; les
    durées. On ne recopie pas le texte des chunks : il est déjà dans l'index,
    l'identifiant suffit à le retrouver, et le journal resterait léger.
    """
    answer = result.answer

    retrieved = [
        {
            "rank": r.rank,
            "chunk_id": r.chunk.chunk_id,
            "source": r.chunk.source,
            "page_start": r.chunk.page_start,
            "page_end": r.chunk.page_end,
            "score": round(r.score, 4),
        }
        for r in answer.results
    ]

    citations = [
        {
            "number": c.number,
            "source": c.source,
            "page_start": c.page_start,
            "page_end": c.page_end,
        }
        for c in answer.citations
    ]

    completion = answer.completion
    if completion is None:
        provider = None
        model = None
        tokens_in = 0
        tokens_out = 0
        cost_usd = None
        finish_reason = None
        generation_s = 0.0
    else:
        provider = completion.provider
        model = completion.model
        tokens_in = completion.tokens_in
        tokens_out = completion.tokens_out
        if provider == "ollama":
            cost_usd = 0.0
        else:
            cost_usd = estimate_cost(model, tokens_in, tokens_out)
        finish_reason = completion.finish_reason
        generation_s = round(completion.latency_s, 3)

    return {
        "timestamp": result.timestamp,
        "question": answer.question,
        "course": result.course,
        "retriever": result.retriever_name,
        "k": result.k,
        "retrieved": retrieved,
        "answer": answer.text,
        "refused": answer.refused,
        "citations": citations,
        "invalid_citations": answer.invalid_citations,
        "provider": provider,
        "model": model,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "cost_usd": cost_usd,
        "finish_reason": finish_reason,
        "retrieval_s": round(result.retrieval_s, 4),
        "generation_s": generation_s,
        "total_s": round(result.total_s, 3),
    }


# --------------------------------------------------------------------------
# Fourni : journal, résumé, indexation, assemblage
# --------------------------------------------------------------------------
def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    """Ajoute un enregistrement en fin de fichier JSONL (une ligne JSON par enregistrement).

    Elle crée le dossier si besoin et ouvre le fichier en mode ajout : chaque
    question ajoute une ligne, rien n'est réécrit. Le format JSONL se lit
    ligne par ligne, s'ajoute sans relire le fichier, et un enregistrement
    corrompu n'abîme que sa propre ligne.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Relit un fichier JSONL ; un fichier absent donne une liste vide.
    """
    path = Path(path)
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def summarize_log(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Calcule les indicateurs de fonctionnement à partir du journal.

    Elle renvoie le nombre de questions, le taux de refus, la part de réponses
    non refusées sans aucune citation, la part de réponses avec une citation
    invalide, la durée moyenne, le coût total (et le nombre de questions à
    prix inconnu) et la liste des modèles utilisés. Ce sont des indicateurs
    d'observabilité, pas encore de qualité : ils disent comment le système se
    comporte, pas s'il répond juste (ce sera la Partie 3).
    """
    n = len(records)
    if n == 0:
        return {"n_queries": 0}
    answered = [r for r in records if not r["refused"]]
    costs = [r["cost_usd"] for r in records if r["cost_usd"] is not None]
    return {
        "n_queries": n,
        "refusal_rate": sum(r["refused"] for r in records) / n,
        "no_citation_rate": (sum(1 for r in answered if not r["citations"]) / len(answered)) if answered else 0.0,
        "invalid_citation_rate": sum(1 for r in records if r["invalid_citations"]) / n,
        "mean_total_s": sum(r["total_s"] for r in records) / n,
        "total_cost_usd": sum(costs),
        "unknown_cost_queries": n - len(costs),
        "models": sorted({r["model"] for r in records if r["model"]}),
    }


def build_index(settings: Any, embedder: Any = None, count_tokens: Any = None) -> VectorStore:
    """Construit l'index complet : PDF → pages → chunks → vecteurs → index sauvegardé.

    Elle prend la configuration et, pour les tests, un encodeur et un
    compteur de tokens, et renvoie le VectorStore rempli après l'avoir
    sauvegardé dans INDEX_DIR. C'est toute la Partie 1 en une fonction ; la
    commande 'python -m ragcours index' l'appelle.
    """
    if embedder is None:
        embedder = make_embedder(settings)
    if count_tokens is None:
        count_tokens = make_hf_token_counter(settings.embedding_model)
    pages = load_directory(settings.data_dir)
    chunks = chunk_pages(pages, settings.chunk_size, settings.chunk_overlap, count_tokens)
    store = VectorStore(dim=embedder.dim, model_name=embedder.model_name)
    store.add(chunks, embedder.embed_documents([chunk.text for chunk in chunks]))
    store.save(settings.index_dir)
    return store


def build_pipeline(
    settings: Any,
    embedder: Any = None,
    llm: Any = None,
    log_path: Path | None = DEFAULT_LOG_PATH,
) -> RAGPipeline:
    """Assemble un pipeline prêt à répondre, depuis la configuration et l'index sauvegardé.

    Elle charge l'index en vérifiant le modèle d'embedding, crée le retriever
    dense et le client LLM, et renvoie un RAGPipeline avec k = TOP_K. Les
    paramètres 'embedder' et 'llm' servent aux tests et à réutiliser des
    composants déjà chargés.
    """
    if embedder is None:
        embedder = make_embedder(settings)
    store = VectorStore.load(settings.index_dir, expected_model=embedder.model_name)
    retriever = DenseRetriever(embedder, store)
    if llm is None:
        llm = make_llm_client(settings)
    return RAGPipeline(retriever, llm, k=settings.top_k, log_path=log_path)