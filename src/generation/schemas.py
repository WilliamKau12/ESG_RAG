"""Modèles Pydantic pour la génération."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from src.retrieval.schemas import RetrievedChunk


class AnswerDomain(str, Enum):
    """Domaine spécialisé du prompt."""

    GENERAL = "general"
    FINANCIAL = "financial"
    ESG = "esg"


class Citation(BaseModel):
    """Citation associée à un marqueur [N] dans la réponse."""

    citation_id: int = Field(..., ge=1, description="Numéro [N] dans la réponse")
    chunk_id: str
    document_id: str
    source_path: str
    page_start: int = Field(..., ge=1)
    page_end: int = Field(..., ge=1)
    company: str | None = None
    fiscal_year: int | None = None
    snippet: str = Field(default="", description="Extrait court (max ~200 chars)")

    @property
    def short_label(self) -> str:
        """Format humain : `[Source: rapport.pdf, p.42]`."""
        from pathlib import Path

        name = Path(self.source_path).name if self.source_path else "doc"
        if self.page_start == self.page_end:
            return f"[Source: {name}, p.{self.page_start}]"
        return f"[Source: {name}, p.{self.page_start}-{self.page_end}]"


class GeneratedAnswer(BaseModel):
    """Réponse complète produite par le pipeline RAG."""

    model_config = ConfigDict(use_enum_values=True)

    question: str
    answer: str = Field(default="", description="Réponse avec marqueurs [N] inline")
    answer_with_sources: str = Field(
        default="",
        description="Réponse avec citations humaines `[Source: doc.pdf, p.42]` inline",
    )
    citations: list[Citation] = Field(default_factory=list)
    used_chunk_ids: list[str] = Field(default_factory=list)

    no_answer: bool = False
    refusal_reason: str | None = None

    domain: AnswerDomain = AnswerDomain.GENERAL
    raw_llm_response: str = ""

    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    hallucination_score: float | None = Field(default=None, ge=0.0, le=1.0)
    metadata: dict[str, Any] = Field(default_factory=dict)


class GenerationContext(BaseModel):
    """Contexte d'entrée pour la génération."""

    question: str = Field(..., min_length=1)
    chunks: list[RetrievedChunk] = Field(default_factory=list)
    domain: AnswerDomain = AnswerDomain.GENERAL
    max_chunks: int = Field(default=5, ge=1, le=20)
