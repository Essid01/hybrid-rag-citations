"""Application settings, read from environment variables and `.env`."""

from pathlib import Path
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from hybrid_rag.chunking.strategies import Strategy


class Settings(BaseSettings):
    """Runtime configuration.

    Claude model identifiers have no default on purpose: they must be chosen explicitly.
    Empty variables are ignored so that a copied `.env.example` stays valid.
    """

    model_config = SettingsConfigDict(env_file=".env", env_ignore_empty=True, extra="ignore")

    anthropic_api_key: SecretStr | None = None
    llm_model: str | None = None
    judge_model: str | None = None
    llm_cache_enabled: bool = True

    embedding_model: str = "BAAI/bge-small-en-v1.5"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    # "cross-encoder" (local) or "llm" (the judge model scores passages).
    reranker_type: Literal["cross-encoder", "llm"] = "cross-encoder"

    # Host names the API answers to, comma-separated. "api" is its name inside docker compose.
    allowed_hosts: str = "localhost,127.0.0.1,api"

    data_dir: Path = Path("data")
    cache_dir: Path = Path(".cache")
    # Empty: embedded Qdrant under `data_dir`. Otherwise a server URL.
    qdrant_url: str | None = None

    chunking_strategy: Strategy = "recursive"
    dedup_threshold: float = 0.95
    top_k: int = 10
    rerank_candidates: int = 20
    final_k: int = 5
    dense_weight: float = 0.7
    sparse_weight: float = 0.3
    # Below this retrieval confidence the pipeline refuses without calling the LLM.
    # Provisional: calibrate it with the evaluation report.
    abstention_threshold: float = 0.05
