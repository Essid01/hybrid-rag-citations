"""Application settings, read from environment variables and `.env`."""

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration.

    Model identifiers have no default on purpose: they must be chosen explicitly.
    Empty variables are ignored so that a copied `.env.example` stays valid.
    """

    model_config = SettingsConfigDict(env_file=".env", env_ignore_empty=True, extra="ignore")

    anthropic_api_key: SecretStr | None = None
    llm_model: str | None = None
    judge_model: str | None = None
    embedding_model: str | None = None
    reranker_model: str | None = None
    llm_cache_enabled: bool = True
