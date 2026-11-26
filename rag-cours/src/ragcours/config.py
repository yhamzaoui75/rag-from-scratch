"""Configuration centralisée du projet.

Toute la configuration vient de variables d'environnement (ou d'un fichier .env).
Le reste du code ne lit JAMAIS os.environ : il reçoit un objet Settings.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

from dotenv import load_dotenv

# URL par défaut de chaque fournisseur. Ollama imite l'API d'OpenAI sur /v1.
DEFAULT_BASE_URLS: dict[str, str] = {
    "openai": "https://api.openai.com/v1",
    "ollama": "http://localhost:11434/v1",
}


@dataclass(frozen=True)
class Settings:
    """Paramètres du projet. frozen=True : non modifiables après création."""

    llm_provider: str
    llm_model: str
    llm_base_url: str
    # repr=False : la clé n'apparaît jamais quand on affiche l'objet (logs, print).
    openai_api_key: str | None = field(default=None, repr=False)
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    chunk_size: int = 512
    chunk_overlap: int = 64
    top_k: int = 5
    data_dir: Path = Path("data/raw")
    index_dir: Path = Path("data/index")


def _parse_int(env: Mapping[str, str], name: str, default: int, minimum: int) -> int:
    """Lit une variable entière, avec une valeur par défaut et un minimum."""
    raw = env.get(name)
    if raw is None:  # variable absente -> valeur par défaut
        return default
    try:
        value = int(raw)  # int("3.5"), int("abc"), int("") lèvent ValueError
    except ValueError:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from None
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def load_settings(env: Mapping[str, str]) -> Settings:
    """Construit et valide un Settings à partir d'un dictionnaire de variables.

    Fonction pure : elle ne lit pas os.environ, elle lit seulement `env`.
    """
    provider = env.get("LLM_PROVIDER", "ollama").strip().lower()
    if provider not in DEFAULT_BASE_URLS:
        raise ValueError(
            f"LLM_PROVIDER must be one of {sorted(DEFAULT_BASE_URLS)}, got {provider!r}"
        )

    model = env.get("LLM_MODEL", "").strip()
    if not model:
        raise ValueError("LLM_MODEL is required")

    api_key = env.get("OPENAI_API_KEY") or None  # chaîne vide -> None
    if provider == "openai" and api_key is None:
        raise ValueError("OPENAI_API_KEY is required when LLM_PROVIDER=openai")

    chunk_size = _parse_int(env, "CHUNK_SIZE", default=512, minimum=1)
    chunk_overlap = _parse_int(env, "CHUNK_OVERLAP", default=64, minimum=0)
    if chunk_overlap >= chunk_size:
        raise ValueError(
            f"CHUNK_OVERLAP ({chunk_overlap}) must be < CHUNK_SIZE ({chunk_size})"
        )

    return Settings(
        llm_provider=provider,
        llm_model=model,
        llm_base_url=env.get("LLM_BASE_URL") or DEFAULT_BASE_URLS[provider],
        openai_api_key=api_key,
        embedding_model=env.get("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"),
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        top_k=_parse_int(env, "TOP_K", default=5, minimum=1),
        data_dir=Path(env.get("DATA_DIR", "data/raw")),
        index_dir=Path(env.get("INDEX_DIR", "data/index")),
    )


def get_settings() -> Settings:
    """Seul point d'entrée qui touche au vrai environnement.

    load_dotenv() copie le contenu de .env dans os.environ
    (sans écraser une variable déjà définie dans le terminal).
    """
    load_dotenv()
    return load_settings(os.environ)