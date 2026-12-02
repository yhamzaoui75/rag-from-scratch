"""Vérification de la brique 6 : interroge le LLM configuré et affiche ce que ça coûte.

Le script envoie deux fois la même question courte au LLM, à température 0,
puis affiche la réponse, les tokens, la latence, la raison d'arrêt, le coût
estimé et si les deux réponses sont identiques (reproductibilité). Par
défaut il utilise le fournisseur du .env ; --provider et --model permettent
de comparer sans modifier le .env. Outil, sans test.

Usage :
    uv run python scripts/llm_check.py                                   # .env (Ollama)
    uv run python scripts/llm_check.py --provider openai --model gpt-4.1-mini
    uv run python scripts/llm_check.py --provider openai --model gpt-5.4-nano
"""

import argparse
import os

from dotenv import load_dotenv

from ragcours.config import load_settings
from ragcours.llm import estimate_cost, is_reasoning_model, make_llm_client

parser = argparse.ArgumentParser(description="Test du client LLM.")
parser.add_argument("--provider", choices=["openai", "ollama"], default=None)
parser.add_argument("--model", default=None)
parser.add_argument("--max-tokens", type=int, default=200)
args = parser.parse_args()

load_dotenv()
env = dict(os.environ)
if args.provider:
    env["LLM_PROVIDER"] = args.provider
    env.pop("LLM_BASE_URL", None)  # sinon on garderait l'URL de l'autre fournisseur
if args.model:
    env["LLM_MODEL"] = args.model
settings = load_settings(env)
llm = make_llm_client(settings)

messages = [
    {"role": "system", "content": "You are a teaching assistant. Answer in two sentences."},
    {"role": "user", "content": "What is the bias-variance trade-off?"},
]

print(f"Fournisseur : {llm.provider} | modèle : {llm.model} | URL : {llm.base_url}")
if llm.provider == "openai" and is_reasoning_model(llm.model):
    print("Modèle de raisonnement : température non envoyée, réponses non déterministes.")
print()

answers = []
for attempt in (1, 2):
    completion = llm.complete(messages, temperature=0.0, max_tokens=args.max_tokens)
    answers.append(completion.text)
    cost = estimate_cost(llm.model, completion.tokens_in, completion.tokens_out)
    cost_label = "gratuit (local)" if llm.provider == "ollama" else (
        f"{cost:.6f} $" if cost is not None else "prix inconnu (ajouter le modèle à PRICES_PER_MILLION)"
    )
    print(f"--- Appel {attempt} ---")
    print(completion.text.strip() or "(réponse vide)")
    print(
        f"[{completion.tokens_in} tokens en entrée, {completion.tokens_out} en sortie, "
        f"{completion.latency_s:.2f} s, arrêt : {completion.finish_reason}, coût : {cost_label}]\n"
    )

print(f"Réponses identiques : {answers[0] == answers[1]}")
print(f"Total session : {llm.calls} appels, {llm.tokens_in} + {llm.tokens_out} tokens")