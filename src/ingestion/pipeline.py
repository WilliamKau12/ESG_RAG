"""Pipeline d'ingestion de bout en bout.

Usage CLI :
    python -m src.ingestion.pipeline                  # ingère tout data/raw
    python -m src.ingestion.pipeline path/to/foo.pdf  # ingère un fichier
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.config.logging import get_logger
from src.config.settings import settings
from src.ingestion.chunking import DocumentChunker
from src.ingestion.exceptions import IngestionError
from src.ingestion.metadata_extractor import enrich_metadata
from src.ingestion.pdf_loader import PDFLoader
from src.ingestion.schemas import Chunk, RawDocument

logger = get_logger(__name__)


def ingest_file(path: Path) -> tuple[RawDocument, list[Chunk]]:
    """Ingère un PDF : chargement → enrichissement métadonnées → chunking."""
    loader = PDFLoader()
    raw = loader.load(path)

    enriched_meta = enrich_metadata(raw)
    raw = RawDocument(metadata=enriched_meta, pages=raw.pages)

    chunker = DocumentChunker()
    chunks = chunker.chunk(raw)
    return raw, chunks


def persist_chunks(chunks: list[Chunk], document_id: str) -> Path:
    """Sauvegarde les chunks au format JSONL dans data/processed/."""
    out_dir = settings.processed_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{document_id[:12]}.jsonl"

    with out_path.open("w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(chunk.model_dump(), ensure_ascii=False, default=str) + "\n")

    logger.info("ingestion.persisted", path=str(out_path), n_chunks=len(chunks))
    return out_path


def ingest_directory(directory: Path | None = None) -> dict[str, int]:
    """Ingère tous les PDFs d'un dossier (par défaut : data/raw)."""
    directory = directory or settings.raw_dir
    pdfs = sorted(directory.rglob("*.pdf"))
    if not pdfs:
        logger.warning("ingestion.empty_dir", directory=str(directory))
        return {}

    results: dict[str, int] = {}
    for pdf in pdfs:
        try:
            _, chunks = ingest_file(pdf)
            persist_chunks(chunks, document_id=chunks[0].document_id if chunks else pdf.stem)
            results[pdf.name] = len(chunks)
        except IngestionError as exc:
            logger.error("ingestion.failed", path=str(pdf), error=str(exc))
            results[pdf.name] = 0
    return results


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Pipeline d'ingestion ESG_RAG : PDF → chunks JSONL"
    )
    parser.add_argument(
        "target",
        nargs="?",
        type=Path,
        default=settings.raw_dir,
        help="Fichier PDF ou dossier (défaut: data/raw)",
    )
    args = parser.parse_args(argv)

    target: Path = args.target
    if target.is_file():
        try:
            _, chunks = ingest_file(target)
            persist_chunks(chunks, document_id=chunks[0].document_id if chunks else target.stem)
            print(f"✓ {target.name} → {len(chunks)} chunks")
            return 0
        except IngestionError as exc:
            print(f"✗ {target.name} : {exc}", file=sys.stderr)
            return 1
    elif target.is_dir():
        results = ingest_directory(target)
        if not results:
            print(f"Aucun PDF trouvé dans {target}", file=sys.stderr)
            return 1
        for name, n in results.items():
            status = "✓" if n > 0 else "✗"
            print(f"{status} {name} → {n} chunks")
        return 0 if all(n > 0 for n in results.values()) else 1
    else:
        print(f"Cible introuvable : {target}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(_main())
