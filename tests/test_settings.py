"""Tests pour la configuration."""

from pathlib import Path

from src.config.settings import Settings, settings


def test_settings_defaults() -> None:
    s = Settings()
    assert s.env == "dev"
    assert s.llm_provider == "ollama"
    assert s.embedding_model.startswith("intfloat/")
    assert s.chunk_size > s.chunk_overlap
    assert 0.0 <= s.confidence_threshold <= 1.0


def test_settings_paths_exist() -> None:
    assert isinstance(settings.project_root, Path)
    assert settings.raw_dir.exists()
    assert settings.processed_dir.exists()
    assert settings.vector_db_dir.exists()


def test_settings_env_override(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.setenv("RAG_LLM_MODEL", "llama3.1:8b")
    monkeypatch.setenv("RAG_CHUNK_SIZE", "512")
    s = Settings()
    assert s.llm_model == "llama3.1:8b"
    assert s.chunk_size == 512
