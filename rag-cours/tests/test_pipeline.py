"""Tests de la brique 8 : pipeline, journal JSONL, indexation, interface en ligne de commande.

Tout tourne hors ligne : HashEmbedder pour les vecteurs, compteur de mots
pour les tokens, faux LLM pour les réponses, PDF générés dans un dossier
temporaire pour l'indexation de bout en bout.
"""

import json
from datetime import datetime

import pymupdf
import pytest

from ragcours.chunking import Chunk
from ragcours.cli import main
from ragcours.config import load_settings
from ragcours.embeddings import HashEmbedder
from ragcours.llm import Completion
from ragcours.pipeline import (
    PipelineResult,
    RAGPipeline,
    append_jsonl,
    build_index,
    build_pipeline,
    read_jsonl,
    summarize_log,
    to_log_record,
)
from ragcours.prompts import NO_ANSWER
from ragcours.retrieval import DenseRetriever
from ragcours.store import VectorStore

TEXTS = [
    ("rl", "dqn.pdf", 15, "the target network stabilizes deep Q learning updates"),
    ("rl", "ddpg.pdf", 11, "a replay buffer stores transitions for off policy learning"),
    ("stat", "sangnier.pdf", 41, "a kernel is a symmetric positive semi definite function"),
]


class FakeLLM:
    """Renvoie un texte fixe, enregistre les appels."""

    def __init__(self, text="The target network stabilizes learning [1].", provider="openai", model="gpt-4.1-mini"):
        self.text, self.provider, self.model = text, provider, model
        self.calls = 0

    def complete(self, messages, temperature=0.0, max_tokens=512):
        self.calls += 1
        return Completion(self.text, self.model, self.provider, 1000, 50, 0.25, "stop")


class SpyRetriever:
    """Retriever qui enregistre ses appels et délègue à un vrai DenseRetriever."""

    name = "spy"

    def __init__(self, inner):
        self.inner, self.calls = inner, []

    def retrieve(self, query, k, course=None):
        self.calls.append({"query": query, "k": k, "course": course})
        return self.inner.retrieve(query, k=k, course=course)


def make_retriever() -> DenseRetriever:
    embedder = HashEmbedder(dim=128)
    chunks = [Chunk(f"{src}::0000", text, src, course, page, page, len(text.split()))
              for course, src, page, text in TEXTS]
    store = VectorStore(dim=embedder.dim, model_name=embedder.model_name)
    store.add(chunks, embedder.embed_documents([c.text for c in chunks]))
    return DenseRetriever(embedder, store)


# --------------------------------------------------------------------------
# RAGPipeline.answer
# --------------------------------------------------------------------------
def test_answer_chains_retrieval_and_generation():
    pipeline = RAGPipeline(make_retriever(), FakeLLM(), k=2)
    result = pipeline.answer("why a target network in deep Q learning")

    assert isinstance(result, PipelineResult)
    assert result.answer.text == "The target network stabilizes learning [1]."
    assert result.answer.citations[0].source == "dqn.pdf"
    assert (result.retriever_name, result.k, result.course) == ("dense", 2, None)
    assert 0 <= result.retrieval_s <= result.total_s


def test_answer_passes_question_k_and_course_to_the_retriever():
    spy = SpyRetriever(make_retriever())
    pipeline = RAGPipeline(spy, FakeLLM(), k=3)
    pipeline.answer("replay buffer", course="rl")
    pipeline.answer("kernel", k=1)
    assert spy.calls == [
        {"query": "replay buffer", "k": 3, "course": "rl"},
        {"query": "kernel", "k": 1, "course": None},
    ]


@pytest.mark.parametrize("k", [0, -2])
def test_invalid_k_raises(k):
    pipeline = RAGPipeline(make_retriever(), FakeLLM(), k=2)
    with pytest.raises(ValueError, match="k"):
        pipeline.answer("kernel", k=k)


def test_invalid_default_k_raises_at_construction():
    with pytest.raises(ValueError, match="k"):
        RAGPipeline(make_retriever(), FakeLLM(), k=0)


def test_timestamp_is_iso_utc():
    result = RAGPipeline(make_retriever(), FakeLLM(), k=1).answer("kernel")
    parsed = datetime.fromisoformat(result.timestamp)
    assert parsed.utcoffset().total_seconds() == 0


def test_unknown_course_gives_refusal_without_llm_call():
    llm = FakeLLM()
    result = RAGPipeline(make_retriever(), llm, k=2).answer("kernel", course="physics")
    assert result.answer.refused is True
    assert result.answer.text == NO_ANSWER
    assert llm.calls == 0


# --------------------------------------------------------------------------
# Journal JSONL
# --------------------------------------------------------------------------
def test_each_answer_appends_one_json_line(tmp_path):
    log = tmp_path / "logs" / "queries.jsonl"
    pipeline = RAGPipeline(make_retriever(), FakeLLM(), k=2, log_path=log)
    pipeline.answer("target network")
    pipeline.answer("replay buffer")

    lines = log.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert [json.loads(line)["question"] for line in lines] == ["target network", "replay buffer"]


def test_no_log_path_writes_nothing(tmp_path):
    RAGPipeline(make_retriever(), FakeLLM(), k=1).answer("kernel")
    assert list(tmp_path.iterdir()) == []


def test_log_record_contains_what_is_needed_to_debug_and_evaluate():
    result = RAGPipeline(make_retriever(), FakeLLM(), k=2).answer("why a target network in deep Q learning")
    record = to_log_record(result)

    assert record["question"] == "why a target network in deep Q learning"
    assert (record["retriever"], record["k"], record["course"]) == ("dense", 2, None)
    assert record["retrieved"][0] == {
        "rank": 1, "chunk_id": "dqn.pdf::0000", "source": "dqn.pdf",
        "page_start": 15, "page_end": 15, "score": record["retrieved"][0]["score"],
    }
    assert isinstance(record["retrieved"][0]["score"], float)
    assert record["answer"] == "The target network stabilizes learning [1]."
    assert record["refused"] is False
    assert record["citations"] == [{"number": 1, "source": "dqn.pdf", "page_start": 15, "page_end": 15}]
    assert record["invalid_citations"] == []
    assert (record["provider"], record["model"]) == ("openai", "gpt-4.1-mini")
    assert (record["tokens_in"], record["tokens_out"]) == (1000, 50)
    assert record["cost_usd"] == pytest.approx((1000 * 0.40 + 50 * 1.60) / 1_000_000)
    assert record["finish_reason"] == "stop"
    for key in ("timestamp", "retrieval_s", "generation_s", "total_s"):
        assert key in record
    json.dumps(record)  # sérialisable tel quel


def test_log_record_never_contains_chunk_text():
    # Le texte des chunks est déjà dans l'index : le copier gonflerait le
    # journal sans rien apporter. On garde l'identifiant.
    result = RAGPipeline(make_retriever(), FakeLLM(), k=3).answer("kernel")
    serialized = json.dumps(to_log_record(result))
    assert "symmetric positive semi definite" not in serialized


def test_local_model_cost_is_zero_and_refusal_without_llm_has_no_model():
    local = RAGPipeline(make_retriever(), FakeLLM(provider="ollama", model="llama3.2:3b"), k=1).answer("kernel")
    assert to_log_record(local)["cost_usd"] == 0.0

    refused = RAGPipeline(make_retriever(), FakeLLM(), k=1).answer("kernel", course="physics")
    record = to_log_record(refused)
    assert (record["provider"], record["model"], record["cost_usd"]) == (None, None, None)
    assert (record["tokens_in"], record["tokens_out"]) == (0, 0)
    assert record["retrieved"] == []


def test_read_jsonl_round_trip_and_missing_file(tmp_path):
    path = tmp_path / "log.jsonl"
    assert read_jsonl(path) == []
    append_jsonl(path, {"a": 1, "texte": "é"})
    append_jsonl(path, {"a": 2})
    assert read_jsonl(path) == [{"a": 1, "texte": "é"}, {"a": 2}]


def test_summarize_log():
    base = {"citations": [{"number": 1}], "invalid_citations": [], "total_s": 2.0,
            "cost_usd": 0.001, "model": "gpt-4.1-mini", "refused": False}
    records = [
        base,
        {**base, "citations": [], "total_s": 4.0},
        {**base, "invalid_citations": [7], "cost_usd": None, "model": "x"},
        {**base, "refused": True, "citations": []},
    ]
    summary = summarize_log(records)
    assert summary["n_queries"] == 4
    assert summary["refusal_rate"] == 0.25
    assert summary["no_citation_rate"] == pytest.approx(1 / 3)
    assert summary["invalid_citation_rate"] == 0.25
    assert summary["mean_total_s"] == 2.5
    assert summary["total_cost_usd"] == pytest.approx(0.003)
    assert summary["unknown_cost_queries"] == 1
    assert summary["models"] == ["gpt-4.1-mini", "x"]
    assert summarize_log([]) == {"n_queries": 0}


# --------------------------------------------------------------------------
# Indexation et assemblage de bout en bout
# --------------------------------------------------------------------------
def make_corpus(root):
    for course, name, body in [
        ("rl", "dqn.pdf", "the target network stabilizes deep Q learning updates in practice"),
        ("stat", "kernels.pdf", "a kernel is a symmetric positive semi definite function on pairs"),
    ]:
        folder = root / course
        folder.mkdir(parents=True)
        document = pymupdf.open()
        document.new_page().insert_text((72, 72), body, fontsize=11)
        document.save(folder / name)
        document.close()


def test_build_index_then_build_pipeline_end_to_end(tmp_path):
    make_corpus(tmp_path / "raw")
    settings = load_settings({
        "LLM_PROVIDER": "ollama", "LLM_MODEL": "fake", "DATA_DIR": str(tmp_path / "raw"),
        "INDEX_DIR": str(tmp_path / "index"), "CHUNK_SIZE": "64", "CHUNK_OVERLAP": "8", "TOP_K": "1",
    })
    embedder = HashEmbedder(dim=128)

    store = build_index(settings, embedder=embedder, count_tokens=lambda t: len(t.split()))
    assert len(store) == 2
    assert (tmp_path / "index" / "manifest.json").exists()

    pipeline = build_pipeline(settings, embedder=embedder, llm=FakeLLM(), log_path=tmp_path / "q.jsonl")
    result = pipeline.answer("symmetric positive kernel")
    assert result.answer.citations[0].source == "kernels.pdf"
    assert result.k == 1
    assert len(read_jsonl(tmp_path / "q.jsonl")) == 1


# --------------------------------------------------------------------------
# Interface en ligne de commande (commande stats)
# --------------------------------------------------------------------------
def test_cli_stats_summarizes_a_log(tmp_path, capsys):
    log = tmp_path / "q.jsonl"
    append_jsonl(log, {"citations": [{"number": 1}], "invalid_citations": [], "total_s": 1.5,
                       "cost_usd": 0.0007, "model": "gpt-4.1-mini", "refused": False})
    assert main(["stats", "--log", str(log)]) == 0
    output = capsys.readouterr().out
    assert "questions" in output and "1" in output
    assert "gpt-4.1-mini" in output


def test_cli_stats_on_missing_log_returns_error_code(tmp_path, capsys):
    assert main(["stats", "--log", str(tmp_path / "missing.jsonl")]) == 1
    assert "vide ou absent" in capsys.readouterr().out