"""CLI interactif : poser une question sur la base indexée.

Usage :
    python -m src.generation.ask "Quelles sont les émissions Scope 1 de TotalAcme ?"
    python -m src.generation.ask --top-k 5 --no-rerank "..."
    python -m src.generation.ask --company "TotalAcme" --year 2023 "..."
"""

from __future__ import annotations

import argparse
import sys
from typing import Any

from src.config.logging import get_logger
from src.config.settings import settings
from src.evaluation.hallucination_detector import HallucinationDetector
from src.generation.llm_chain import AnswerGenerator
from src.generation.schemas import AnswerDomain, GeneratedAnswer, GenerationContext
from src.retrieval.bm25 import BM25Index
from src.retrieval.embeddings import HuggingFaceE5Embeddings
from src.retrieval.reranker import CrossEncoderReranker
from src.retrieval.retriever import HybridRetriever
from src.retrieval.schemas import RetrievalQuery
from src.retrieval.vector_store import ChromaVectorStore

logger = get_logger(__name__)


def _build_filters(args: argparse.Namespace) -> dict[str, Any]:
    f: dict[str, Any] = {}
    if args.company:
        f["company"] = args.company
    if args.year:
        f["fiscal_year"] = int(args.year)
    if args.doc_type:
        f["document_type"] = args.doc_type
    return f


def ask(
    question: str,
    *,
    top_k: int = 5,
    use_rerank: bool = True,
    use_evaluation: bool = True,
    use_self_consistency: bool = False,
    filters: dict[str, Any] | None = None,
    domain: AnswerDomain = AnswerDomain.GENERAL,
) -> GeneratedAnswer:
    """Pipeline complet : retrieve → rerank → generate → (évaluation hallucinations)."""
    vs = ChromaVectorStore()
    bm = BM25Index()
    if vs.count() == 0:
        return GeneratedAnswer(
            question=question,
            no_answer=True,
            refusal_reason=(
                "La base vectorielle est vide. Lance d'abord `make ingest` puis `make index`."
            ),
            answer="Aucun document indexé. Ingère et indexe d'abord les rapports.",
            answer_with_sources="Aucun document indexé. Ingère et indexe d'abord les rapports.",
        )

    embeddings = HuggingFaceE5Embeddings()
    retriever = HybridRetriever(embeddings=embeddings, vector_store=vs, bm25_index=bm)

    query = RetrievalQuery(
        query=question,
        top_k=max(top_k * 3, 10),
        filters=filters or {},
        use_mmr=True,
        use_reranker=use_rerank,
    )
    candidates = retriever.retrieve(query)

    if use_rerank and candidates:
        rr = CrossEncoderReranker(graceful=True)
        candidates = rr.rerank(question, candidates, top_n=top_k)
    else:
        candidates = candidates[:top_k]

    evaluator = (
        HallucinationDetector(embeddings=embeddings) if use_evaluation else None
    )
    generator = AnswerGenerator(
        evaluator=evaluator, run_self_consistency=use_self_consistency
    )
    return generator.generate(
        GenerationContext(
            question=question, chunks=candidates, domain=domain, max_chunks=top_k
        )
    )


def _print_answer(answer: GeneratedAnswer) -> None:
    print("\n" + "=" * 72)
    print("QUESTION :", answer.question)
    print("=" * 72)
    if answer.no_answer:
        print("\n[REFUS]", answer.refusal_reason)
        print(answer.answer)
    else:
        print("\nRÉPONSE (avec sources):\n")
        print(answer.answer_with_sources)
        print(f"\nConfiance : {answer.confidence:.2f}")
        if answer.hallucination_score is not None:
            print(f"Hallucination score : {answer.hallucination_score:.2f}")
        report = answer.metadata.get("hallucination_report")
        if isinstance(report, dict):
            print(f"  - NLI score        : {report.get('nli_score', 0):.2f}")
            print(f"  - Grounding score  : {report.get('grounding_score', 0):.2f}")
            print(f"  - Consistency      : {report.get('consistency_score', 1):.2f}")
            print(f"  - Décision         : {report.get('decision', 'n/a')}")
            for r in report.get("reasons", []):
                print(f"      • {r}")
            for s in report.get("suspicious_passages", []):
                print(f"      ⚠ passage suspect : « {s} »")
        if answer.metadata.get("warnings"):
            print("Avertissements :", answer.metadata["warnings"])
        print("\nSOURCES :")
        for c in answer.citations:
            print(f"  [{c.citation_id}] {c.short_label}")
            print(f"      {c.snippet}")
    print("=" * 72 + "\n")


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pose une question à la base RAG indexée.")
    parser.add_argument("question", help="La question (entre guillemets)")
    parser.add_argument("--top-k", type=int, default=5, help="Nombre d'extraits utilisés")
    parser.add_argument("--no-rerank", action="store_true", help="Désactiver le reranking")
    parser.add_argument(
        "--no-eval", action="store_true", help="Désactiver la détection d'hallucinations"
    )
    parser.add_argument(
        "--self-consistency",
        action="store_true",
        help="Activer la self-consistency (génère N réponses, plus lent)",
    )
    parser.add_argument("--company", help="Filtrer par entreprise")
    parser.add_argument("--year", type=int, help="Filtrer par année fiscale")
    parser.add_argument(
        "--doc-type",
        choices=["financial", "esg", "unknown"],
        help="Filtrer par type de document",
    )
    parser.add_argument(
        "--domain",
        choices=["general", "financial", "esg"],
        default="general",
        help="Spécialisation du prompt (auto-détectée par défaut)",
    )
    args = parser.parse_args(argv)

    settings.ensure_dirs()

    try:
        answer = ask(
            args.question,
            top_k=args.top_k,
            use_rerank=not args.no_rerank,
            use_evaluation=not args.no_eval,
            use_self_consistency=args.self_consistency,
            filters=_build_filters(args),
            domain=AnswerDomain(args.domain),
        )
    except Exception as exc:
        print(f"Erreur : {exc}", file=sys.stderr)
        return 1

    _print_answer(answer)
    return 0 if not answer.no_answer else 2


if __name__ == "__main__":
    raise SystemExit(_main())
