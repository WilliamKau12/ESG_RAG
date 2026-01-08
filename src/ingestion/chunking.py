"""Découpage des documents en chunks prêts à être indexés.

Stratégie :
- Le texte des pages est découpé via `RecursiveCharacterTextSplitter` (LangChain),
  avec des séparateurs adaptés (titres de section, paragraphes, phrases).
- Chaque table extraite par pdfplumber donne lieu à **un chunk dédié** (markdown),
  pour préserver la structure tabulaire utile aux RAG financiers.
- Chaque chunk porte les métadonnées du document + page_start/page_end.
"""

from __future__ import annotations

from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config.logging import get_logger
from src.config.settings import settings
from src.ingestion.exceptions import ChunkingError
from src.ingestion.schemas import Chunk, RawDocument

logger = get_logger(__name__)

# Séparateurs ordonnés du plus structurant au plus fin
DEFAULT_SEPARATORS: list[str] = [
    "\n\n",       # paragraphes
    "\n",         # lignes
    ". ",         # phrases (en)
    ". ",         # phrases (avec espace insécable)
    " ",          # mots
    "",           # caractères (dernier recours)
]


def _build_text_splitter(
    chunk_size: int,
    chunk_overlap: int,
) -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=DEFAULT_SEPARATORS,
        keep_separator=True,
        add_start_index=False,
    )


class DocumentChunker:
    """Convertit un `RawDocument` en liste de `Chunk` enrichis."""

    def __init__(
        self,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> None:
        self.chunk_size = chunk_size or settings.chunk_size
        self.chunk_overlap = chunk_overlap or settings.chunk_overlap
        if self.chunk_overlap >= self.chunk_size:
            raise ChunkingError(
                f"chunk_overlap ({self.chunk_overlap}) doit être < chunk_size ({self.chunk_size})"
            )
        self._splitter = _build_text_splitter(self.chunk_size, self.chunk_overlap)

    def chunk(self, document: RawDocument) -> list[Chunk]:
        """Découpe le document en chunks (texte + tables)."""
        doc_id = document.metadata.file_hash
        base_meta = document.metadata.to_chunk_metadata()
        chunks: list[Chunk] = []
        chunk_index = 0

        # 1) Tables dédiées (un chunk par table)
        for page in document.pages:
            for tbl_md in page.tables_markdown:
                if not tbl_md.strip():
                    continue
                chunks.append(
                    Chunk(
                        chunk_id=f"{doc_id[:12]}-c{chunk_index:05d}",
                        document_id=doc_id,
                        text=tbl_md,
                        page_start=page.page_number,
                        page_end=page.page_number,
                        chunk_index=chunk_index,
                        is_table=True,
                        metadata=base_meta,
                    )
                )
                chunk_index += 1

        # 2) Texte : on découpe page par page pour conserver page_number par chunk
        for page in document.pages:
            if not page.text or not page.text.strip():
                continue
            for piece in self._splitter.split_text(page.text):
                if len(piece.strip()) < 30:
                    continue  # bruit
                chunks.append(
                    Chunk(
                        chunk_id=f"{doc_id[:12]}-c{chunk_index:05d}",
                        document_id=doc_id,
                        text=piece.strip(),
                        page_start=page.page_number,
                        page_end=page.page_number,
                        chunk_index=chunk_index,
                        is_table=False,
                        metadata=base_meta,
                    )
                )
                chunk_index += 1

        logger.info(
            "chunking.done",
            document=document.metadata.source_path,
            n_chunks=len(chunks),
            n_tables=sum(1 for c in chunks if c.is_table),
        )
        return chunks
