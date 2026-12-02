"""Client LLM unique pour OpenAI et Ollama.

Ollama expose une API « compatible OpenAI » sur http://localhost:11434/v1 :
on utilise donc un seul SDK ('openai') pour les deux fournisseurs, en ne
changeant que l'URL, la clé et le nom du modèle, lus dans le '.env'
(LLM_PROVIDER, LLM_MODEL, LLM_BASE_URL). Le reste du pipeline appelle
seulement 'LLMClient.complete(messages)' et ne sait pas qui répond.

« Compatible » ne veut pas dire « identique » : les paramètres acceptés
diffèrent selon le fournisseur et le modèle. Toutes ces différences sont
isolées dans une seule méthode, 'build_request' (patron « adaptateur ») :
- Ollama attend 'max_tokens' et accepte une température quelconque ;
- les modèles OpenAI récents attendent 'max_completion_tokens' ('max_tokens'
  est déprécié) ;
- les modèles de raisonnement d'OpenAI (familles o1/o3/o4, gpt-5, gpt-6,
  sauf les variantes « chat ») refusent toute température autre que 1 :
  on n'envoie donc pas de température, et leurs réponses ne sont pas
  déterministes.

Le client compte aussi les appels et les tokens consommés, pour suivre le
budget et estimer le coût d'une évaluation avant de la lancer.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

PROVIDERS = ("openai", "ollama")
ROLES = ("system", "user", "assistant")

# Préfixes des modèles de raisonnement OpenAI (pas de température, tokens
# de raisonnement invisibles facturés en sortie).
REASONING_PREFIXES = ("o1", "o3", "o4", "gpt-5", "gpt-6")

# Prix en dollars par million de tokens (entrée, sortie), relevés sur la page
# officielle des tarifs OpenAI le 2 décembre 2026. Ils changent : à vérifier
# avant toute évaluation coûteuse. Un modèle absent donne un coût inconnu.
PRICES_PER_MILLION: dict[str, tuple[float, float]] = {
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1-nano": (0.10, 0.40),
    "gpt-5.4-mini": (0.75, 4.50),
    "gpt-5.4-nano": (0.20, 1.25),
}

Message = dict[str, str]


@dataclass(frozen=True)
class Completion:
    """Réponse d'un LLM, avec ce qu'il faut pour la tracer et la facturer.

    'text' est le texte généré (chaîne vide si le modèle n'a rien produit),
    'model' et 'provider' disent qui a répondu, 'tokens_in' et 'tokens_out'
    mesurent la consommation (0 si le serveur ne la renvoie pas), 'latency_s'
    la durée de l'appel en secondes, et 'finish_reason' la raison de l'arrêt :
    "stop" (fin naturelle) ou "length" (limite de tokens atteinte, réponse
    tronquée). On garde ces métadonnées parce que le pipeline les journalisera
    pour chaque question, et que l'évaluation en tirera coût et latence.

    Notes:
        - Une réponse vide avec finish_reason == "length" est le symptôme
          d'un modèle de raisonnement qui a épuisé son budget de tokens à
          « réfléchir » avant d'écrire : augmenter max_tokens.
    """

    text: str
    model: str
    provider: str
    tokens_in: int
    tokens_out: int
    latency_s: float
    finish_reason: str | None


def is_reasoning_model(model: str) -> bool:
    """Indique si un modèle OpenAI est un modèle de raisonnement.

    Elle prend un nom de modèle et renvoie True s'il commence par un préfixe
    de modèle de raisonnement (o1, o3, o4, gpt-5, gpt-6) sans être une
    variante « chat » (comme gpt-5-chat-latest, qui accepte la température).
    Ces modèles refusent une température autre que 1 et produisent des
    tokens de raisonnement invisibles, facturés comme tokens de sortie. La
    règle par préfixe est une heuristique : un nouveau modèle peut la
    contredire, et l'API le signalera par une erreur 400 explicite.

    Notes:
        - 'str.startswith' accepte un tuple de préfixes.
    """
    return model.startswith(REASONING_PREFIXES) and "chat" not in model


def estimate_cost(model: str, tokens_in: int, tokens_out: int) -> float | None:
    """Estime le coût en dollars d'un appel, ou None si le prix du modèle est inconnu.

    Elle prend un nom de modèle et les tokens d'entrée et de sortie, et
    renvoie le coût calculé avec 'PRICES_PER_MILLION'. Un modèle absent de la
    table renvoie None plutôt qu'un zéro trompeur ; les modèles locaux
    (Ollama) sont gratuits, mais c'est à l'appelant de le savoir. Sert à
    chiffrer une évaluation avant de la lancer.

    Notes:
        - Prix par million : coût = tokens × prix / 1 000 000.
    """
    if model not in PRICES_PER_MILLION:
        return None
    price_in, price_out = PRICES_PER_MILLION[model]
    return (tokens_in * price_in + tokens_out * price_out) / 1_000_000


def _validate_messages(messages: Sequence[Message]) -> None:
    """Vérifie qu'une conversation est bien formée avant de l'envoyer.

    Elle prend une liste de messages et lève 'ValueError' si la liste est
    vide, si un message n'est pas un dictionnaire avec un rôle connu
    ("system", "user", "assistant") et un contenu de type chaîne. Échouer
    ici, avec un message clair, évite une erreur 400 de l'API plus obscure
    et un appel réseau inutile.
    """
    if not messages:
        raise ValueError("messages must not be empty")
    for message in messages:
        if not isinstance(message, dict):
            raise ValueError(f"each message must be a dict, got {type(message).__name__}")
        if message.get("role") not in ROLES:
            raise ValueError(f"message role must be one of {ROLES}, got {message.get('role')!r}")
        if not isinstance(message.get("content"), str):
            raise ValueError("message content must be a string")


class LLMClient:
    """Client de chat pour OpenAI ou Ollama, derrière une seule méthode 'complete'.

    Il prend un fournisseur ("openai" ou "ollama"), un nom de modèle, une URL
    d'API, une clé (inutile pour Ollama), un délai maximal, un nombre de
    nouvelles tentatives et, pour les tests, un client déjà construit. Il
    garde des compteurs cumulés (appels, tokens d'entrée et de sortie) pour
    suivre la consommation d'une session. Le reste du pipeline ne voit que
    'complete(messages) -> Completion' : changer de fournisseur se fait dans
    le '.env', sans toucher au code.
    """

    def __init__(
        self,
        provider: str,
        model: str,
        base_url: str,
        api_key: str | None = None,
        timeout: float = 120.0,
        max_retries: int = 2,
        client: Any | None = None,
    ) -> None:
        if provider not in PROVIDERS:
            raise ValueError(f"provider must be one of {PROVIDERS}, got {provider!r}")
        if client is None:
            from openai import OpenAI

            client = OpenAI(
                base_url=base_url,
                api_key=api_key or "ollama",
                timeout=timeout,
                max_retries=max_retries,
            )
        self._client = client
        self.provider = provider
        self.model = model
        self.base_url = base_url
        self.calls = 0
        self.tokens_in = 0
        self.tokens_out = 0

    def build_request(
        self, messages: Sequence[Message], temperature: float, max_tokens: int
    ) -> dict[str, Any]:
        """Construit les paramètres de la requête, adaptés au fournisseur et au modèle.

        Elle prend la conversation, la température et la longueur maximale de
        la réponse, valide le tout, et renvoie le dictionnaire de paramètres à
        passer à 'chat.completions.create'. C'est le seul endroit du projet
        qui connaît les différences entre fournisseurs : 'max_tokens' pour
        Ollama, 'max_completion_tokens' pour OpenAI, et pas de température
        pour les modèles de raisonnement OpenAI, qui la refusent. Fonction
        sans effet de bord, donc testable sans réseau.

        Notes:
            - Température dans [0, 2] (bornes de l'API) ; 0 rend la réponse
              quasi déterministe, indispensable pour une évaluation
              reproductible.
            - Avec un modèle de raisonnement, la température demandée est
              ignorée : ses réponses varient d'un appel à l'autre.
        """
        _validate_messages(messages)
        if not 0.0 <= temperature <= 2.0:
            raise ValueError(f"temperature must be in [0, 2], got {temperature}")
        if max_tokens < 1:
            raise ValueError(f"max_tokens must be >= 1, got {max_tokens}")

        request: dict[str, Any] = {"model": self.model, "messages": list(messages)}
        if self.provider == "ollama":
            request["temperature"] = temperature
            request["max_tokens"] = max_tokens
        elif is_reasoning_model(self.model):
            request["max_completion_tokens"] = max_tokens
        else:
            request["temperature"] = temperature
            request["max_completion_tokens"] = max_tokens
        return request

    def complete(
        self, messages: Sequence[Message], temperature: float = 0.0, max_tokens: int = 512
    ) -> Completion:
        """Envoie une conversation au LLM et renvoie sa réponse avec ses métadonnées.

        Elle prend la conversation, la température (0 par défaut, pour la
        reproductibilité) et la longueur maximale de la réponse, et renvoie
        une 'Completion'. Elle met à jour les compteurs du client. Si le
        serveur est injoignable (Ollama non lancé, pas de réseau), elle lève
        'ConnectionError' avec l'URL en cause, au lieu de la longue trace du
        SDK ; les autres erreurs de l'API (clé invalide, modèle inconnu,
        quota) remontent telles quelles.

        Notes:
            - 'time.perf_counter()' : l'horloge la plus précise pour mesurer
              une durée.
            - 'response.choices[0].message.content' peut valoir None : on le
              remplace par "".
            - 'response.usage' peut être absent selon le serveur : tokens à 0.
        """
        request = self.build_request(messages, temperature, max_tokens)

        from openai import APIConnectionError

        start = time.perf_counter()
        try:
            response = self._client.chat.completions.create(**request)
        except APIConnectionError as error:
            hint = " Is 'ollama serve' running?" if self.provider == "ollama" else ""
            raise ConnectionError(f"Cannot reach {self.base_url}.{hint}") from error
        latency = time.perf_counter() - start

        choice = response.choices[0]
        usage = getattr(response, "usage", None)
        tokens_in = getattr(usage, "prompt_tokens", 0) or 0
        tokens_out = getattr(usage, "completion_tokens", 0) or 0

        self.calls += 1
        self.tokens_in += tokens_in
        self.tokens_out += tokens_out

        return Completion(
            text=choice.message.content or "",
            model=self.model,
            provider=self.provider,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            latency_s=latency,
            finish_reason=getattr(choice, "finish_reason", None),
        )


def make_llm_client(settings: Any) -> LLMClient:
    """Construit le client LLM décrit par la configuration.

    Elle prend un 'Settings' et renvoie un 'LLMClient' pour le fournisseur,
    le modèle et l'URL du '.env'. La clé OpenAI n'est transmise que si le
    fournisseur est OpenAI : elle ne part jamais vers un autre serveur. La
    configuration a déjà vérifié, à la brique 0, que la clé existe quand
    LLM_PROVIDER=openai.

    Notes:
        - Pas de test réseau ici : la fabrique ne fait qu'assembler.
    """
    api_key = settings.openai_api_key if settings.llm_provider == "openai" else None
    return LLMClient(
        provider=settings.llm_provider,
        model=settings.llm_model,
        base_url=settings.llm_base_url,
        api_key=api_key,
    )