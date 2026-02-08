"""Schemas API : requêtes et réponses HTTP."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from src.generation.schemas import AnswerDomain, Citation, GeneratedAnswer
from src.ingestion.schemas import DocumentMetadata

# ============================== /query ==============================


class QueryRequest(BaseModel):
    model_config = ConfigDict(use_enum_values=True)

    question: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)
    use_rerank: bool = True
    use_evaluation: bool = True
    use_self_consistency: bool = False
    filters: dict[str, Any] = Field(default_factory=dict)
    domain: AnswerDomain = AnswerDomain.GENERAL


class QueryResponse(BaseModel):
    question: str
    answer: str = Field(description="Réponse formatée avec sources humaines inline")
    answer_raw: str = Field(description="Réponse brute du LLM avec marqueurs [N]")
    citations: list[Citation] = Field(default_factory=list)
    no_answer: bool = False
    refusal_reason: str | None = None
    domain: str = "general"
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    hallucination_score: float | None = None
    hallucination_report: dict[str, Any] | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def from_generated(cls, generated: GeneratedAnswer) -> QueryResponse:
        report = generated.metadata.get("hallucination_report")
        # On évite de doublonner le report dans metadata (on l'expose à part)
        meta = {k: v for k, v in generated.metadata.items() if k != "hallucination_report"}
        return cls(
            question=generated.question,
            answer=generated.answer_with_sources or generated.answer,
            answer_raw=generated.answer,
            citations=generated.citations,
            no_answer=generated.no_answer,
            refusal_reason=generated.refusal_reason,
            domain=generated.domain if isinstance(generated.domain, str) else generated.domain.value,
            confidence=generated.confidence,
            hallucination_score=generated.hallucination_score,
            hallucination_report=report if isinstance(report, dict) else None,
            metadata=meta,
        )


# ============================== /ingest ==============================


class IngestResponse(BaseModel):
    filename: str
    document_id: str
    n_chunks: int
    n_indexed: int
    metadata: DocumentMetadata


# ============================== /documents ==============================


class DocumentInfo(BaseModel):
    document_id: str
    n_chunks: int
    title: str | None = None
    company: str | None = None
    fiscal_year: int | None = None
    document_type: str | None = None
    language: str | None = None
    source_path: str | None = None


class DocumentListResponse(BaseModel):
    n_documents: int
    n_chunks_total: int
    documents: list[DocumentInfo]


class DeleteResponse(BaseModel):
    document_id: str
    n_chunks_deleted: int


# ============================== /health ==============================


class ComponentStatus(BaseModel):
    status: Literal["ok", "down", "skipped"]
    detail: str | None = None


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    n_chunks_indexed: int
    n_documents: int
    components: dict[str, ComponentStatus]
