import pytest

from hybrid_rag.config import Settings


def test_empty_variables_fall_back_to_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_MODEL", "")
    monkeypatch.setenv("LLM_CACHE_ENABLED", "")

    settings = Settings(_env_file=None)

    assert settings.llm_model is None
    assert settings.llm_cache_enabled is True


def test_models_are_configured_separately(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_MODEL", "generator")
    monkeypatch.setenv("JUDGE_MODEL", "judge")

    settings = Settings(_env_file=None)

    assert (settings.llm_model, settings.judge_model) == ("generator", "judge")


def test_api_key_is_not_exposed_in_repr(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "not-a-real-key")

    assert "not-a-real-key" not in repr(Settings(_env_file=None))


def test_a_misspelt_reranker_type_is_rejected() -> None:
    with pytest.raises(ValueError, match="reranker_type"):
        Settings(_env_file=None, reranker_type="crossencoder")
