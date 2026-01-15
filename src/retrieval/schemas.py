"""Modèles Pydantic pour le retrieval."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from src.ingestion.schemas import Chunk


class RetrievalMethod(str, Enum):
    """Origine d'un résultat retrieval."""

    DENSE = "dense"
    SPARSE = "sparse"
    HYBRID = "hybrid"
    RERANKED = "reranked"


class RetrievedChunk(BaseModel):
    """Chunk renvoyé par le retriever, avec score et provenance."""

    model_config = ConfigDict(use_enum_values=True)

    chunk: Chunk
    score: float = Field(..., description="Score normalisé (plus haut = meilleur)")
    rank: int = Field(..., ge=0)
    method: RetrievalMethod = RetrievalMethod.HYBRID
    debug: dict[str, Any] = Field(default_factory=dict)

    @property
    def text(self) -> str:
        return self.chunk.text

    @property
    def chunk_id(self) -> str:
        return self.chunk.chunk_id


class RetrievalQuery(BaseModel):
    """Requête de retrieval avec filtres metadata."""

    query: str = Field(..., min_length=1)
    top_k: int = Field(default=10, ge=1, le=100)
    filters: dict[str, Any] = Field(
        default_factory=dict,
        description="Filtres metadata (ex: {'company': 'Acme', 'fiscal_year': 2023})",
    )
    use_mmr: bool = True
    use_reranker: bool = True
    rerank_top_n: int | None = None
