"""Construction du prompt envoyé au LLM : consignes, passages numérotés, question.

C'est ici que se joue la lutte contre les hallucinations. Le prompt impose
au LLM de répondre UNIQUEMENT à partir des passages récupérés, de citer le
numéro du passage qui appuie chaque affirmation, et de refuser avec une
phrase exacte quand les passages ne contiennent pas la réponse. La phrase de
refus est fixe pour que le code puisse la détecter (generate.is_refusal).

Structure des messages :
- message "system" : les règles (SYSTEM_PROMPT), identiques pour toutes les
  questions ;
- message "user" : les passages numérotés [1], [2]… avec fichier et pages,
  puis la question EN DERNIER, juste avant que le modèle écrive.
"""

from __future__ import annotations

from collections.abc import Sequence

from ragcours.llm import Message
from ragcours.store import SearchResult

# Phrase de refus exacte. En anglais, comme le corpus ; le code la cherche
# dans la réponse pour savoir si le LLM a refusé.
NO_ANSWER = "I cannot find this in the course materials."

# Les règles données au LLM. Chacune répond à un risque précis :
# 1. citations obligatoires → chaque affirmation est vérifiable ;
# 2. interdiction du savoir extérieur → pas de réponse « juste mais non
#    fidèle au cours » (risque mesuré par la fidélité, brique 11) ;
# 3. refus exact → le code détecte quand le contexte ne suffit pas ;
# 4. formules cassées par l'extraction PDF (brique 1) → le modèle ne doit
#    pas les reconstruire de mémoire ;
# 5. longueur bornée → réponses courtes, coût maîtrisé.
SYSTEM_PROMPT = f"""You are a teaching assistant answering a student's questions about their master's course notes.

Answer using ONLY the numbered context passages provided by the user. Rules:
1. End every sentence that states a fact with the number of the passage that supports it, in square brackets: [1], or [1, 3] for several passages.
2. Never use knowledge that is not in the passages, even if you know the answer.
3. If the passages do not contain the answer, reply with exactly this sentence and nothing else: {NO_ANSWER}
4. Formulas in the passages may be garbled by PDF extraction. Do not rebuild them from memory: say what the passage states in words.
5. Answer in the language of the question, in at most 5 sentences."""


def page_range(start: int, end: int) -> str:
    """Écrit un intervalle de pages : « p. 5 » ou « p. 12-13 ».

    Renvoie un seul numéro si le chunk tient sur une page, l'intervalle sinon. 
    Utilisée dans le prompt et dans l'affichage des sources, pour que les deux 
    disent la même chose.
    """
    return f"p. {start}" if start == end else f"p. {start}-{end}"


def format_context(results: Sequence[SearchResult]) -> str:
    """Met en forme les passages récupérés en blocs numérotés, avec leur source.

    Chaque passage occupe un bloc : en-tête "[n] fichier, p. x" puis texte du 
    chunk ; les blocs sont séparés par une ligne vide. Une liste vide donne une 
    chaîne vide. Le numéro n est la position dans la liste (à partir de 1) : 
    c'est lui que le LLM citera, et que generate_answer reconvertira.
    """
    blocks: list[str] = []
    for n, result in enumerate(results, start=1):
        chunk = result.chunk
        header = f"[{n}] {chunk.source}, {page_range(chunk.page_start, chunk.page_end)}"
        blocks.append(f"{header}\n{chunk.text}")
    return "\n\n".join(blocks)


def build_messages(question: str, results: Sequence[SearchResult]) -> list[Message]:
    """Construit la conversation envoyée au LLM : règles, passages, question.

    Renvoie deux messages : un "system" contenant SYSTEM_PROMPT, puis un "user" 
    de la forme "Context:\\n\\n<passages>\\n\\nQuestion: <question>". La question 
    est nettoyée et placée en dernier (effet de récence) : le modèle la lit 
    juste avant de répondre.
    """
    user_content = f"Context:\n\n{format_context(results)}\n\nQuestion: {question.strip()}"
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]