"""Modèles Pydantic pour l'ingestion des documents."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class DocumentType(str, Enum):
    """Type de rapport détecté."""

    FINANCIAL = "financial"   # 10-K, 10-Q, URD, rapport annuel financier
    ESG = "esg"               # CSR, durabilité, CDP, GRI, DPEF
    UNKNOWN = "unknown"


class ReportLanguage(str, Enum):
    """Langue principale du rapport."""

    FR = "fr"
    EN = "en"
    OTHER = "other"


class DocumentMetadata(BaseModel):
    """Métadonnées d'un document ingéré."""

    model_config = ConfigDict(use_enum_values=True)

    source_path: str
    file_hash: str = Field(..., description="SHA-256 hex du fichier")
    n_pages: int = Field(..., ge=1)

    company: str | None = None
    fiscal_year: int | None = Field(default=None, ge=1900, le=2100)
    document_type: DocumentType = DocumentType.UNKNOWN
    currency: str | None = Field(default=None, description="Code ISO 4217 (EUR, USD…)")
    sector: str | None = None
    language: ReportLanguage = ReportLanguage.OTHER
    title: str | None = None

    extracted_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    def to_chunk_metadata(self) -> dict[str, Any]:
        """Sérialise les champs utiles pour les métadonnées d'un chunk (filtres)."""
        return {
            "source_path": self.source_path,
            "file_hash": self.file_hash,
            "company": self.company,
            "fiscal_year": self.fiscal_year,
            "document_type": (
                self.document_type.value
                if isinstance(self.document_type, DocumentType)
                else self.document_type
            ),
            "language": (
                self.language.value
                if isinstance(self.language, ReportLanguage)
                else self.language
            ),
            "currency": self.currency,
            "sector": self.sector,
            "title": self.title,
        }


class PageContent(BaseModel):
    """Contenu d'une page de PDF."""

    page_number: int = Field(..., ge=1)
    text: str = ""
    tables_markdown: list[str] = Field(default_factory=list)


class RawDocument(BaseModel):
    """Document brut après extraction PDF."""

    metadata: DocumentMetadata
    pages: list[PageContent]

    @property
    def full_text(self) -> str:
        """Texte concaténé de toutes les pages (sans les tables)."""
        return "\n\n".join(p.text for p in self.pages if p.text.strip())


class Chunk(BaseModel):
    """Chunk prêt à être indexé."""

    chunk_id: str
    document_id: str
    text: str
    page_start: int = Field(..., ge=1)
    page_end: int = Field(..., ge=1)
    chunk_index: int = Field(..., ge=0)
    is_table: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)

    def to_langchain_metadata(self) -> dict[str, Any]:
        """Métadonnées plates pour LangChain/Chroma (types simples uniquement)."""
        flat: dict[str, Any] = {
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "page_start": self.page_start,
            "page_end": self.page_end,
            "chunk_index": self.chunk_index,
            "is_table": self.is_table,
        }
        for k, v in self.metadata.items():
            if v is None or isinstance(v, (str, int, float, bool)):
                flat[k] = v
        return flat
