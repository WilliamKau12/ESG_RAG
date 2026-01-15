"""CLI : indexer les chunks JSONL produits par le pipeline d'ingestion.

Usage :
    python -m src.retrieval.index                     # tout data/processed/
    python -m src.retrieval.index --reset             # purge et recompute
    python -m src.retrieval.index path/to/foo.jsonl   # un seul fichier
    python -m src.retrieval.index --batch 32          # taille de batch d'embedding
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.config.logging import get_logger
from src.config.settings import settings
from src.ingestion.schemas import Chunk
from src.retrieval.bm25 import BM25Index
from src.retrieval.embeddings import HuggingFaceE5Embeddings
from src.retrieval.vector_store import ChromaVectorStore, load_chunks_from_jsonl

logger = get_logger(__name__)


def index_chunks(
    chunks: list[Chunk],
    *,
    vector_store: ChromaVectorStore,
    bm25_index: BM25Index,
    embeddings: HuggingFaceE5Embeddings,
    batch_size: int = 32,
) -> int:
    """Indexe une liste de chunks dans Chroma + BM25. Retourne le nombre indexé."""
    if not chunks:
        return 0
    total = 0
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        vecs = embeddings.embed_documents([c.text for c in batch])
        vector_store.add_chunks(batch, vecs)
        total += len(batch)
    bm25_index.add(chunks)
    logger.info("index.batch_done", n=total)
    return total


def index_jsonl_file(path: Path, **kwargs: object) -> int:
    chunks = load_chunks_from_jsonl(path)
    return index_chunks(chunks, **kwargs)  # type: ignore[arg-type]


def index_directory(directory: Path, **kwargs: object) -> dict[str, int]:
    files = sorted(directory.rglob("*.jsonl"))
    if not files:
        logger.warning("index.no_jsonl", directory=str(directory))
        return {}
    results: dict[str, int] = {}
    for f in files:
        results[f.name] = index_jsonl_file(f, **kwargs)
    return results


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Indexe les chunks JSONL dans Chroma + BM25.")
    parser.add_argument(
        "target",
        nargs="?",
        type=Path,
        default=settings.processed_dir,
        help="Fichier JSONL ou dossier (défaut: data/processed)",
    )
    parser.add_argument("--reset", action="store_true", help="Purge la collection avant indexation")
    parser.add_argument("--batch", type=int, default=32, help="Batch size d'embedding")
    args = parser.parse_args(argv)

    vs = ChromaVectorStore()
    bm = BM25Index()
    if args.reset:
        vs.reset()
        bm.reset()
        print("✓ collection et BM25 réinitialisés")

    embeddings = HuggingFaceE5Embeddings()

    target: Path = args.target
    if target.is_file():
        n = index_jsonl_file(
            target, vector_store=vs, bm25_index=bm, embeddings=embeddings, batch_size=args.batch
        )
        print(f"✓ {target.name} → {n} chunks indexés")
    elif target.is_dir():
        results = index_directory(
            target, vector_store=vs, bm25_index=bm, embeddings=embeddings, batch_size=args.batch
        )
        if not results:
            print(f"Aucun .jsonl dans {target}", file=sys.stderr)
            return 1
        for name, n in results.items():
            print(f"✓ {name} → {n} chunks indexés")
    else:
        print(f"Cible introuvable : {target}", file=sys.stderr)
        return 2

    print(f"\nCollection '{vs.collection_name}' : {vs.count()} chunks au total")
    print(f"BM25 : {len(bm)} chunks")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
