"""Tests du client LLM.

Aucun appel réseau : un faux client imite 'openai.OpenAI' et enregistre les
paramètres reçus. On vérifie la logique qui est la nôtre : l'adaptation des
paramètres au fournisseur et au modèle, la lecture de la réponse, les
compteurs, et le message d'erreur quand le serveur est injoignable.
"""

from types import SimpleNamespace

import openai
import pytest

from ragcours.llm import (
    Completion,
    LLMClient,
    estimate_cost,
    is_reasoning_model,
    make_llm_client,
)

MESSAGES = [
    {"role": "system", "content": "Answer briefly."},
    {"role": "user", "content": "What is overfitting?"},
]


class FakeChatClient:
    """Imite openai.OpenAI : enregistre chaque requête, renvoie une réponse fixe."""

    def __init__(self, text="A model that memorizes noise.", usage=(12, 7), finish="stop", error=None):
        self.requests: list[dict] = []
        self._text, self._usage, self._finish, self._error = text, usage, finish, error
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.requests.append(kwargs)
        if self._error is not None:
            raise self._error
        usage = None
        if self._usage is not None:
            usage = SimpleNamespace(prompt_tokens=self._usage[0], completion_tokens=self._usage[1])
        choice = SimpleNamespace(message=SimpleNamespace(content=self._text), finish_reason=self._finish)
        return SimpleNamespace(choices=[choice], usage=usage)


def client(provider="ollama", model="llama3.2:3b", **fake_kwargs) -> tuple[LLMClient, FakeChatClient]:
    fake = FakeChatClient(**fake_kwargs)
    return LLMClient(provider, model, "http://localhost:11434/v1", client=fake), fake


# --------------------------------------------------------------------------
# Adaptation des paramètres
# --------------------------------------------------------------------------
def test_ollama_request_uses_max_tokens_and_temperature():
    llm, _ = client("ollama", "llama3.2:3b")
    request = llm.build_request(MESSAGES, temperature=0.0, max_tokens=100)
    assert request == {"model": "llama3.2:3b", "messages": MESSAGES, "temperature": 0.0, "max_tokens": 100}


def test_openai_classic_model_uses_max_completion_tokens():
    llm, _ = client("openai", "gpt-4.1-mini")
    request = llm.build_request(MESSAGES, temperature=0.0, max_tokens=100)
    assert request["max_completion_tokens"] == 100
    assert request["temperature"] == 0.0
    assert "max_tokens" not in request


def test_openai_reasoning_model_gets_no_temperature():
    llm, _ = client("openai", "gpt-5.4-mini")
    request = llm.build_request(MESSAGES, temperature=0.0, max_tokens=100)
    assert "temperature" not in request
    assert request["max_completion_tokens"] == 100


@pytest.mark.parametrize(
    "model, expected",
    [
        ("gpt-5.4-mini", True),
        ("gpt-5-nano", True),
        ("o4-mini", True),
        ("gpt-6.1-sol", True),
        ("gpt-5-chat-latest", False),
        ("gpt-4.1-mini", False),
        ("llama3.2:3b", False),
    ],
)
def test_is_reasoning_model(model, expected):
    assert is_reasoning_model(model) is expected


# --------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "messages",
    [
        [],
        [{"role": "robot", "content": "hi"}],
        [{"role": "user", "content": None}],
        ["just a string"],
    ],
)
def test_invalid_messages_raise(messages):
    llm, fake = client()
    with pytest.raises(ValueError):
        llm.complete(messages)
    assert fake.requests == []  # rien n'est envoyé


@pytest.mark.parametrize("temperature", [-0.1, 2.5])
def test_invalid_temperature_raises(temperature):
    llm, _ = client()
    with pytest.raises(ValueError, match="temperature"):
        llm.build_request(MESSAGES, temperature=temperature, max_tokens=10)


def test_invalid_max_tokens_raises():
    llm, _ = client()
    with pytest.raises(ValueError, match="max_tokens"):
        llm.build_request(MESSAGES, temperature=0.0, max_tokens=0)


def test_unknown_provider_raises():
    with pytest.raises(ValueError, match="provider"):
        LLMClient("mistral", "m", "http://x", client=FakeChatClient())


# --------------------------------------------------------------------------
# Réponse
# --------------------------------------------------------------------------
def test_complete_returns_text_and_metadata():
    llm, fake = client(text="Memorizing noise.", usage=(12, 7), finish="stop")
    completion = llm.complete(MESSAGES, temperature=0.0, max_tokens=50)

    assert isinstance(completion, Completion)
    assert completion.text == "Memorizing noise."
    assert (completion.tokens_in, completion.tokens_out) == (12, 7)
    assert (completion.provider, completion.model) == ("ollama", "llama3.2:3b")
    assert completion.finish_reason == "stop"
    assert completion.latency_s >= 0
    assert fake.requests[0]["max_tokens"] == 50


def test_missing_content_becomes_empty_string():
    llm, _ = client(text=None, finish="length")
    completion = llm.complete(MESSAGES)
    assert completion.text == ""
    assert completion.finish_reason == "length"


def test_missing_usage_gives_zero_tokens():
    llm, _ = client(usage=None)
    completion = llm.complete(MESSAGES)
    assert (completion.tokens_in, completion.tokens_out) == (0, 0)


def test_counters_accumulate_across_calls():
    llm, _ = client(usage=(10, 5))
    llm.complete(MESSAGES)
    llm.complete(MESSAGES)
    assert (llm.calls, llm.tokens_in, llm.tokens_out) == (2, 20, 10)


def test_unreachable_server_gives_a_clear_connection_error():
    # Fausse requête minimale : on ne dépend pas de la bibliothèque HTTP
    # interne du SDK, qui change selon ses versions (httpx, httpx2…).
    fake_request = SimpleNamespace(method="POST", url="http://localhost:11434/v1", headers={})
    error = openai.APIConnectionError(request=fake_request)
    llm, _ = client(error=error)
    with pytest.raises(ConnectionError, match="ollama serve"):
        llm.complete(MESSAGES)
    assert llm.calls == 0


# --------------------------------------------------------------------------
# Coût et fabrique
# --------------------------------------------------------------------------
def test_estimate_cost_for_a_known_model():
    # gpt-4.1-mini : 0,40 $ / M en entrée, 1,60 $ / M en sortie.
    assert estimate_cost("gpt-4.1-mini", 1_000_000, 1_000_000) == pytest.approx(2.00)
    assert estimate_cost("gpt-4.1-mini", 1600, 300) == pytest.approx(0.00112)


def test_estimate_cost_for_an_unknown_model_is_none():
    assert estimate_cost("llama3.2:3b", 1000, 1000) is None


def test_make_llm_client_never_sends_the_openai_key_to_ollama():
    settings = SimpleNamespace(
        llm_provider="ollama",
        llm_model="llama3.2:3b",
        llm_base_url="http://localhost:11434/v1",
        openai_api_key="sk-secret",
    )
    llm = make_llm_client(settings)
    assert (llm.provider, llm.model, llm.base_url) == ("ollama", "llama3.2:3b", "http://localhost:11434/v1")
    assert llm._client.api_key == "ollama"