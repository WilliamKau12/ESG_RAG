"""CLI : joue le dataset Q/R par défaut contre l'index réel.

Usage :
    python scripts/run_benchmark.py                       # dataset sample + index existant
    python scripts/run_benchmark.py --dataset path.json   # dataset custom
    python scripts/run_benchmark.py --no-eval             # désactive la détection hallucinations
    python scripts/run_benchmark.py --top-k 8 --no-rerank
    python scripts/run_benchmark.py --ragas               # ajoute les métriques RAGAS

Pré-requis :
    - data/raw contient au moins le PDF synthétique TotalAcme
    - make ingest puis make index pour peupler la base
    - Ollama doit tourner pour appeler le vrai LLM
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.config.logging import get_logger
from src.evaluation.benchmark import build_default_runner, export_report
from src.evaluation.dataset import (
    DEFAULT_DATASET_PATH,
    EvalDataset,
    get_sample_totalacme_dataset,
)
from src.retrieval.bm25 import BM25Index
from src.retrieval.embeddings import HuggingFaceE5Embeddings
from src.retrieval.reranker import CrossEncoderReranker
from src.retrieval.vector_store import ChromaVectorStore

logger = get_logger(__name__)


def _load_dataset(path: Path | None) -> EvalDataset:
    if path is None:
        if DEFAULT_DATASET_PATH.exists():
            return EvalDataset.from_json(DEFAULT_DATASET_PATH)
        return get_sample_totalacme_dataset()
    return EvalDataset.from_json(path)


def _save_default_dataset_if_missing() -> None:
    if not DEFAULT_DATASET_PATH.exists():
        get_sample_totalacme_dataset().to_json(DEFAULT_DATASET_PATH)


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Lance le benchmark Q/R du système RAG.")
    parser.add_argument("--dataset", type=Path, help="Chemin JSON d'un dataset (sinon: sample interne)")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--no-rerank", action="store_true")
    parser.add_argument("--no-eval", action="store_true")
    parser.add_argument("--ragas", action="store_true", help="Active les métriques RAGAS (lent)")
    parser.add_argument(
        "--save-sample-dataset",
        action="store_true",
        help="Sauvegarde le dataset sample dans data/eval/ pour édition",
    )
    args = parser.parse_args(argv)

    if args.save_sample_dataset:
        _save_default_dataset_if_missing()
        print(f"Dataset sample sauvé : {DEFAULT_DATASET_PATH}")
        return 0

    dataset = _load_dataset(args.dataset)
    print(f"Dataset : {dataset.name} ({len(dataset)} exemples)")

    vs = ChromaVectorStore()
    bm = BM25Index()
    if vs.count() == 0:
        print(
            "La base vectorielle est vide. Lance d'abord : make ingest && make index",
            file=sys.stderr,
        )
        return 1

    embeddings = HuggingFaceE5Embeddings()
    reranker = None if args.no_rerank else CrossEncoderReranker(graceful=True)
    from src.generation.llm_chain import OllamaLLM

    runner = build_default_runner(
        embeddings=embeddings,
        vector_store=vs,
        bm25_index=bm,
        llm=OllamaLLM(),
        reranker=reranker,
        use_evaluation=not args.no_eval,
        top_k=args.top_k,
    )
    if args.ragas:
        results, aggregated = runner.run_with_ragas(dataset)
    else:
        results, aggregated = runner.run(dataset)

    print("\n=== Métriques agrégées ===")
    print(json.dumps(aggregated.to_dict(), ensure_ascii=False, indent=2))

    out = export_report(
        dataset=dataset,
        results=results,
        aggregated=aggregated,
        metadata={
            "top_k": args.top_k,
            "use_rerank": not args.no_rerank,
            "use_eval": not args.no_eval,
            "ragas": args.ragas,
        },
    )
    print(f"\nRapport JSON : {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
