"""Tests de la brique 7 : prompt et génération ancrée.

Un faux LLM renvoie un texte choisi à l'avance et enregistre les messages
reçus : on teste la construction du prompt, la lecture des citations, la
détection du refus et le cas « aucun passage », sans appel réseau.
"""

import pytest

from ragcours.chunking import Chunk
from ragcours.generate import (
    Citation,
    GeneratedAnswer,
    extract_citation_numbers,
    generate_answer,
    is_refusal,
)
from ragcours.llm import Completion
from ragcours.prompts import NO_ANSWER, SYSTEM_PROMPT, build_messages, format_context
from ragcours.store import SearchResult


# --------------------------------------------------------------------------
# Aides
# --------------------------------------------------------------------------
def result(rank: int, source: str, start: int, end: int, text: str, course: str = "rl") -> SearchResult:
    chunk = Chunk(f"{source}::{rank:04d}", text, source, course, start, end, len(text.split()))
    return SearchResult(chunk=chunk, score=0.8 - rank / 100, rank=rank)


RESULTS = [
    result(1, "dqn.pdf", 15, 15, "DQN keeps a target network updated every C steps."),
    result(2, "ddpg.pdf", 11, 13, "A replay buffer breaks the correlation between samples."),
]


class FakeLLM:
    """Imite LLMClient : renvoie un texte fixe et enregistre chaque appel."""

    def __init__(self, text: str):
        self.text = text
        self.calls: list[dict] = []

    def complete(self, messages, temperature=0.0, max_tokens=512):
        self.calls.append({"messages": messages, "temperature": temperature, "max_tokens": max_tokens})
        return Completion(self.text, "fake", "ollama", 100, 20, 0.01, "stop")


# --------------------------------------------------------------------------
# Prompt
# --------------------------------------------------------------------------
def test_format_context_numbers_passages_with_source_and_pages():
    expected = (
        "[1] dqn.pdf, p. 15\n"
        "DQN keeps a target network updated every C steps.\n"
        "\n"
        "[2] ddpg.pdf, p. 11-13\n"
        "A replay buffer breaks the correlation between samples."
    )
    assert format_context(RESULTS) == expected


def test_format_context_of_no_result_is_empty():
    assert format_context([]) == ""


def test_build_messages_puts_rules_in_system_and_question_last():
    messages = build_messages("  Why a target network?  ", RESULTS)

    assert [m["role"] for m in messages] == ["system", "user"]
    assert messages[0]["content"] == SYSTEM_PROMPT
    user = messages[1]["content"]
    assert user.startswith("Context:\n\n[1] dqn.pdf, p. 15")
    assert user.endswith("Question: Why a target network?")  # question nettoyée, en dernier


def test_system_prompt_states_the_exact_refusal_sentence():
    # Le code détecte le refus en cherchant cette phrase exacte :
    # le prompt doit donc la donner mot pour mot.
    assert NO_ANSWER in SYSTEM_PROMPT


# --------------------------------------------------------------------------
# Lecture des citations
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "text, expected",
    [
        ("It uses a target network [1].", [1]),
        ("Both help [2, 1].", [2, 1]),
        ("See [1][2] and again [1].", [1, 2]),
        ("Cited [3,4] then [10].", [3, 4, 10]),
        ("No citation here.", []),
        ("Ignore [a], [] and (2019).", []),
    ],
)
def test_extract_citation_numbers(text, expected):
    assert extract_citation_numbers(text) == expected


@pytest.mark.parametrize(
    "text, expected",
    [
        (NO_ANSWER, True),
        (f"  {NO_ANSWER.upper()}  ", True),
        ("The target network stabilizes learning [1].", False),
    ],
)
def test_is_refusal(text, expected):
    assert is_refusal(text) is expected


# --------------------------------------------------------------------------
# Génération
# --------------------------------------------------------------------------
def test_generate_answer_maps_citations_to_sources():
    llm = FakeLLM("A replay buffer decorrelates samples [2]. DQN uses a target network [1].")
    answer = generate_answer("Why?", RESULTS, llm)

    assert isinstance(answer, GeneratedAnswer)
    assert answer.refused is False
    assert answer.citations == [
        Citation(number=2, source="ddpg.pdf", course="rl", page_start=11, page_end=13),
        Citation(number=1, source="dqn.pdf", course="rl", page_start=15, page_end=15),
    ]
    assert answer.invalid_citations == []
    assert answer.results == RESULTS
    assert answer.completion is not None


def test_generate_answer_flags_citations_to_missing_passages():
    llm = FakeLLM("It uses a target network [1] and prioritized replay [7].")
    answer = generate_answer("Why?", RESULTS, llm)
    assert [c.number for c in answer.citations] == [1]
    assert answer.invalid_citations == [7]


def test_generate_answer_detects_refusal_and_keeps_no_citation():
    llm = FakeLLM(NO_ANSWER)
    answer = generate_answer("What is the capital of France?", RESULTS, llm)
    assert answer.refused is True
    assert answer.citations == []


def test_no_passage_means_refusal_without_calling_the_llm():
    llm = FakeLLM("should not be used")
    answer = generate_answer("Anything?", [], llm)
    assert answer.refused is True
    assert answer.text == NO_ANSWER
    assert answer.completion is None
    assert llm.calls == []  # aucun appel payant


def test_generate_answer_calls_the_llm_deterministically():
    llm = FakeLLM("Answer [1].")
    generate_answer("Why a target network?", RESULTS, llm, max_tokens=300)
    call = llm.calls[0]
    assert call["temperature"] == 0.0
    assert call["max_tokens"] == 300
    assert call["messages"] == build_messages("Why a target network?", RESULTS)


def test_answer_text_is_stripped():
    answer = generate_answer("Why?", RESULTS, FakeLLM("\n  Answer [1].  \n"))
    assert answer.text == "Answer [1]."