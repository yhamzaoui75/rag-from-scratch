"""Tests de la brique 0 : configuration centralisée.

Principe testé : load_settings() reçoit l'environnement en ARGUMENT
(un dict), elle ne lit jamais os.environ directement. C'est ce qui rend
chaque test indépendant et reproductible.
"""

import dataclasses
from pathlib import Path

import pytest

from ragcours.config import Settings, load_settings

# Environnement minimal valide, réutilisé par la plupart des tests.
MINIMAL_ENV = {"LLM_PROVIDER": "ollama", "LLM_MODEL": "llama3.2:3b"}


def test_defaults_with_minimal_env():
    s = load_settings(MINIMAL_ENV)
    assert isinstance(s, Settings)
    assert s.llm_provider == "ollama"
    assert s.llm_model == "llama3.2:3b"
    assert s.llm_base_url == "http://localhost:11434/v1"
    assert s.chunk_size == 512
    assert s.chunk_overlap == 64
    assert s.top_k == 5
    assert s.embedding_model == "BAAI/bge-small-en-v1.5"


def test_paths_are_path_objects():
    s = load_settings({**MINIMAL_ENV, "DATA_DIR": "some/dir"})
    assert s.data_dir == Path("some/dir")
    assert isinstance(s.index_dir, Path)


def test_openai_requires_api_key():
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        load_settings({"LLM_PROVIDER": "openai", "LLM_MODEL": "some-model"})


def test_openai_with_key_uses_openai_base_url():
    s = load_settings(
        {"LLM_PROVIDER": "openai", "LLM_MODEL": "some-model", "OPENAI_API_KEY": "sk-test"}
    )
    assert s.llm_base_url == "https://api.openai.com/v1"
    assert s.openai_api_key == "sk-test"


def test_explicit_base_url_overrides_default():
    s = load_settings({**MINIMAL_ENV, "LLM_BASE_URL": "http://192.168.1.10:11434/v1"})
    assert s.llm_base_url == "http://192.168.1.10:11434/v1"


def test_provider_is_normalized():
    s = load_settings({**MINIMAL_ENV, "LLM_PROVIDER": "  OLLAMA "})
    assert s.llm_provider == "ollama"


def test_unknown_provider_raises():
    with pytest.raises(ValueError, match="LLM_PROVIDER"):
        load_settings({**MINIMAL_ENV, "LLM_PROVIDER": "mistral"})


def test_missing_model_raises():
    with pytest.raises(ValueError, match="LLM_MODEL"):
        load_settings({"LLM_PROVIDER": "ollama"})


@pytest.mark.parametrize("bad_value", ["abc", "0", "-5", "3.5", ""])
def test_invalid_chunk_size_raises(bad_value):
    with pytest.raises(ValueError, match="CHUNK_SIZE"):
        load_settings({**MINIMAL_ENV, "CHUNK_SIZE": bad_value})


def test_overlap_must_be_smaller_than_chunk_size():
    with pytest.raises(ValueError, match="CHUNK_OVERLAP"):
        load_settings({**MINIMAL_ENV, "CHUNK_SIZE": "100", "CHUNK_OVERLAP": "100"})


def test_overlap_zero_is_allowed():
    s = load_settings({**MINIMAL_ENV, "CHUNK_OVERLAP": "0"})
    assert s.chunk_overlap == 0


def test_settings_are_immutable():
    s = load_settings(MINIMAL_ENV)
    with pytest.raises(dataclasses.FrozenInstanceError):
        s.top_k = 10


def test_api_key_not_in_repr():
    s = load_settings(
        {"LLM_PROVIDER": "openai", "LLM_MODEL": "m", "OPENAI_API_KEY": "sk-secret-123"}
    )
    assert "sk-secret-123" not in repr(s)


def test_load_settings_ignores_process_environment(monkeypatch):
    # On pollue le vrai environnement du processus...
    monkeypatch.setenv("LLM_PROVIDER", "nimportequoi")
    monkeypatch.setenv("CHUNK_SIZE", "pas_un_entier")
    # ...et load_settings doit l'ignorer, car on lui passe son propre dict.
    s = load_settings(MINIMAL_ENV)
    assert s.llm_provider == "ollama"
    assert s.chunk_size == 512