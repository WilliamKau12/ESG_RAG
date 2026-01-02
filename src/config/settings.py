"""Configuration centrale du projet basée sur pydantic-settings.

Toutes les variables sont surchargeables via le fichier `.env` ou des variables
d'environnement (préfixées par `RAG_`). Voir `.env.example`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Settings globaux du système RAG."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        env_prefix="RAG_",
        extra="ignore",
        case_sensitive=False,
    )

    # --- Environnement ---
    env: Literal["dev", "test", "prod"] = "dev"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    # --- Chemins ---
    project_root: Path = PROJECT_ROOT
    data_dir: Path = PROJECT_ROOT / "data"
    raw_dir: Path = PROJECT_ROOT / "data" / "raw"
    processed_dir: Path = PROJECT_ROOT / "data" / "processed"
    vector_db_dir: Path = PROJECT_ROOT / "data" / "vector_db"

    # --- LLM (Ollama local) ---
    llm_provider: Literal["ollama"] = "ollama"
    ollama_base_url: str = "http://localhost:11434"
    llm_model: str = "mistral:7b-instruct"
    llm_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    llm_max_tokens: int = 1024
    llm_timeout: int = 120

    # --- Embeddings ---
    embedding_provider: Literal["huggingface"] = "huggingface"
    embedding_model: str = "intfloat/multilingual-e5-base"
    embedding_device: Literal["cpu", "mps", "cuda"] = "cpu"

    # --- Reranker (cross-encoder) ---
    reranker_model: str = "BAAI/bge-reranker-base"
    reranker_top_n: int = 5

    # --- NLI (détection hallucinations) ---
    nli_model: str = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"

    # --- Vector store (Chroma) ---
    chroma_collection_name: str = "esg_rag"
    chroma_distance: Literal["cosine", "l2", "ip"] = "cosine"

    # --- Chunking ---
    chunk_size: int = 1000
    chunk_overlap: int = 150

    # --- Retrieval ---
    retrieval_top_k: int = 10            # avant reranking
    retrieval_use_hybrid: bool = True    # BM25 + dense
    retrieval_bm25_weight: float = Field(default=0.4, ge=0.0, le=1.0)
    retrieval_use_mmr: bool = True
    retrieval_mmr_lambda: float = Field(default=0.5, ge=0.0, le=1.0)

    # --- Génération / Citations ---
    require_citations: bool = True
    refuse_below_confidence: bool = True

    # --- Hallucination detection ---
    hallucination_self_consistency_n: int = 3
    hallucination_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    confidence_threshold: float = Field(default=0.4, ge=0.0, le=1.0)

    # --- API ---
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_cors_origins: list[str] = ["*"]

    # --- UI ---
    ui_port: int = 8501

    def ensure_dirs(self) -> None:
        """Crée les dossiers de données s'ils n'existent pas."""
        for d in (self.data_dir, self.raw_dir, self.processed_dir, self.vector_db_dir):
            d.mkdir(parents=True, exist_ok=True)


settings = Settings()
settings.ensure_dirs()
