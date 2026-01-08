"""Module d'ingestion : PDF → chunks enrichis."""

from src.ingestion.chunking import DocumentChunker
from src.ingestion.exceptions import (
    ChunkingError,
    EmptyDocumentError,
    IngestionError,
    MetadataExtractionError,
    PDFLoadError,
)
from src.ingestion.metadata_extractor import enrich_metadata
from src.ingestion.pdf_loader import PDFLoader, compute_file_hash
from src.ingestion.pipeline import ingest_directory, ingest_file, persist_chunks
from src.ingestion.schemas import (
    Chunk,
    DocumentMetadata,
    DocumentType,
    PageContent,
    RawDocument,
    ReportLanguage,
)

__all__ = [
    "Chunk",
    "ChunkingError",
    "DocumentChunker",
    "DocumentMetadata",
    "DocumentType",
    "EmptyDocumentError",
    "IngestionError",
    "MetadataExtractionError",
    "PDFLoadError",
    "PDFLoader",
    "PageContent",
    "RawDocument",
    "ReportLanguage",
    "compute_file_hash",
    "enrich_metadata",
    "ingest_directory",
    "ingest_file",
    "persist_chunks",
]
