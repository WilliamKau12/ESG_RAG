"""Chargement de PDF avec préservation des tables (pdfplumber)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pdfplumber

from src.config.logging import get_logger
from src.ingestion.exceptions import EmptyDocumentError, PDFLoadError
from src.ingestion.preprocessing import (
    clean_table,
    clean_text,
    remove_repeated_headers_footers,
    table_to_markdown,
)
from src.ingestion.schemas import DocumentMetadata, PageContent, RawDocument

logger = get_logger(__name__)


def compute_file_hash(path: Path, chunk_size: int = 1 << 16) -> str:
    """SHA-256 du fichier pour identification stable."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


class PDFLoader:
    """Charge un PDF et retourne un RawDocument (texte + tables par page).

    Le loader ne fait pas l'extraction de métadonnées sémantiques — il fournit
    seulement les métadonnées techniques (chemin, hash, nombre de pages).
    L'enrichissement est fait par MetadataExtractor.
    """

    def __init__(
        self,
        *,
        extract_tables: bool = True,
        clean_headers_footers: bool = True,
    ) -> None:
        self.extract_tables = extract_tables
        self.clean_headers_footers = clean_headers_footers

    def load(self, path: str | Path) -> RawDocument:
        """Charge le PDF et retourne un RawDocument.

        Raises:
            PDFLoadError: si le PDF ne peut pas être ouvert.
            EmptyDocumentError: si aucune page n'a de contenu textuel.
        """
        path = Path(path)
        if not path.exists():
            raise PDFLoadError(f"Fichier introuvable : {path}")
        if path.suffix.lower() != ".pdf":
            raise PDFLoadError(f"Format non supporté (attendu .pdf) : {path.suffix}")

        logger.info("pdf.load.start", path=str(path))
        try:
            pages, n_total = self._extract_pages(path)
        except PDFLoadError:
            raise
        except Exception as exc:
            raise PDFLoadError(f"Échec d'ouverture du PDF {path.name}: {exc}") from exc

        if not any(p.text.strip() or p.tables_markdown for p in pages):
            raise EmptyDocumentError(
                f"Le document {path.name} ne contient pas de texte exploitable "
                "(possible PDF scanné non OCRisé)."
            )

        metadata = DocumentMetadata(
            source_path=str(path.resolve()),
            file_hash=compute_file_hash(path),
            n_pages=n_total,
        )
        logger.info("pdf.load.done", path=path.name, n_pages=n_total)
        return RawDocument(metadata=metadata, pages=pages)

    def _extract_pages(self, path: Path) -> tuple[list[PageContent], int]:
        raw_texts: list[str] = []
        raw_tables_per_page: list[list[str]] = []

        with pdfplumber.open(str(path)) as pdf:
            n_total = len(pdf.pages)
            if n_total == 0:
                raise PDFLoadError(f"PDF vide : {path.name}")

            for page in pdf.pages:
                text = page.extract_text() or ""
                tables_md: list[str] = []
                if self.extract_tables:
                    try:
                        for raw_table in page.extract_tables() or []:
                            cleaned = clean_table(raw_table)
                            if cleaned and len(cleaned) >= 2:
                                tables_md.append(table_to_markdown(cleaned))
                    except Exception as exc:
                        logger.warning(
                            "pdf.tables.extract_failed",
                            page=page.page_number,
                            error=str(exc),
                        )
                raw_texts.append(text)
                raw_tables_per_page.append(tables_md)

        if self.clean_headers_footers:
            raw_texts = remove_repeated_headers_footers(raw_texts)

        pages = [
            PageContent(
                page_number=i + 1,
                text=clean_text(raw_texts[i]),
                tables_markdown=raw_tables_per_page[i],
            )
            for i in range(n_total)
        ]
        return pages, n_total
