"""Génération ancrée : réponse du LLM, lecture des citations, détection du refus.

'generate_answer' envoie la question et les passages au LLM (prompt de
prompts.py), puis analyse la réponse :
- les citations [n] sont converties en sources (fichier, pages, cours) ;
- une citation vers un passage qui n'existe pas (ex. [7] avec 5 passages) est
  signalée à part : c'est un signe d'hallucination, détectable sans rien
  coûter ;
- la phrase de refus exacte marque une réponse « je ne sais pas ».
Si le retriever n'a renvoyé aucun passage (filtre sur un cours vide), on
refuse directement, sans appeler le LLM.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from ragcours.llm import Completion
from ragcours.prompts import NO_ANSWER, build_messages
from ragcours.store import SearchResult

# Une citation : un crochet ouvrant, un ou plusieurs nombres séparés par des
# virgules (espaces permis), un crochet fermant. Exemples reconnus : [1],
# [2, 3], [1,4]. Non reconnus : [a], [], (2019).
# 'match.group(1)' donne ce qu'il y a entre les crochets, ex. "2, 3".
_CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


@dataclass(frozen=True)
class Citation:
    """Une source citée dans la réponse : numéro du passage et sa localisation.

    'number' est le numéro [n] utilisé par le LLM, les autres champs viennent 
    du chunk correspondant. C'est ce que l'utilisateur ouvre pour vérifier la 
    réponse, et ce que l'évaluation comparera aux pages attendues.
    """

    number: int
    source: str
    course: str
    page_start: int
    page_end: int


@dataclass(frozen=True)
class GeneratedAnswer:
    """Réponse complète du système, avec tout ce qu'il faut pour la vérifier et l'évaluer.

    Contient la réponse, le statut de refus, les citations valides et invalides 
    (hallucinations), les passages envoyés au LLM et la réponse brute du client 
    (None si le LLM n'a pas été appelé, par exemple pour un refus direct).
    """

    question: str
    text: str
    refused: bool
    citations: list[Citation]
    invalid_citations: list[int]
    results: list[SearchResult]
    completion: Completion | None


def extract_citation_numbers(text: str) -> list[int]:
    """Renvoie les numéros cités, sans doublon, dans l'ordre de première apparition.

    Reconnaît "[1]", "[2, 3]", "[1,4]" et extrait les entiers. Les crochets 
    non-numériques sont ignorés. L'ordre de première apparition reflète l'ordre 
    dans lequel le LLM utilise ses sources.
    """
    seen: list[int] = []
    for match in _CITATION.finditer(text):
        for part in match.group(1).split(","):
            number = int(part.strip())
            if number not in seen:
                seen.append(number)
    return seen


def is_refusal(text: str) -> bool:
    """Indique si le LLM a refusé (phrase de refus présente, sans tenir compte de la casse).

    La comparaison ignore la casse parce que les petits modèles recopient 
    parfois la phrase avec des majuscules différentes.
    """
    return NO_ANSWER.lower() in text.lower()


def generate_answer(
    question: str, results: Sequence[SearchResult], llm: Any, max_tokens: int = 512
) -> GeneratedAnswer:
    """Fait rédiger une réponse ancrée dans les passages, puis l'analyse.

    Sans passage, renvoie un refus direct (NO_ANSWER, completion=None) sans 
    appeler le LLM. Sinon, appelle le LLM à température 0, nettoie le texte, 
    détecte le refus, puis convertit chaque numéro cité : entre 1 et le nombre 
    de passages, il devient une Citation ; au-delà, c'est une hallucination 
    (invalid_citations). Un refus ne porte aucune citation.
    """
    results = list(results)
    if not results:
        return GeneratedAnswer(
            question=question,
            text=NO_ANSWER,
            refused=True,
            citations=[],
            invalid_citations=[],
            results=[],
            completion=None,
        )

    messages = build_messages(question, results)
    completion = llm.complete(messages, temperature=0.0, max_tokens=max_tokens)
    text = completion.text.strip()
    refused = is_refusal(text)

    citations: list[Citation] = []
    invalid_citations: list[int] = []
    if not refused:
        for number in extract_citation_numbers(text):
            if 1 <= number <= len(results):
                result = results[number - 1]
                citations.append(
                    Citation(
                        number=number,
                        source=result.chunk.source,
                        course=result.chunk.course,
                        page_start=result.chunk.page_start,
                        page_end=result.chunk.page_end,
                    )
                )
            else:
                invalid_citations.append(number)

    return GeneratedAnswer(
        question=question,
        text=text,
        refused=refused,
        citations=citations,
        invalid_citations=invalid_citations,
        results=results,
        completion=completion,
    )