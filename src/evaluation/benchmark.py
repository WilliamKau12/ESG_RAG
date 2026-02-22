"""Orchestrateur de benchmark : joue un dataset Q/R contre le pipeline complet.

Le bench est conçu pour être utilisable avec :
- Le pipeline réel (Chroma persistant + Ollama),
- Ou un pipeline en mémoire injecté pour les tests/le CI.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.config.logging import get_logger
from src.config.settings import settings
from src.evaluation.dataset import EvalDataset, EvalExample
from src.evaluation.hallucination_detector import HallucinationDetector
from src.evaluation.metrics import (
    AggregateMetrics,
    ExampleResult,
    aggregate,
    score_example,
)
from src.generation.llm_chain import AnswerGenerator, LLMProtocol
from src.generation.schemas import AnswerDomain, GeneratedAnswer, GenerationContext
from src.retrieval.bm25 import BM25Index
from src.retrieval.embeddings import EmbeddingsProtocol
from src.retrieval.reranker import RerankerProtocol
from src.retrieval.retriever import HybridRetriever
from src.retrieval.schemas import RetrievalQuery, RetrievedChunk
from src.retrieval.vector_store import ChromaVectorStore

logger = get_logger(__name__)


class BenchmarkRunner:
    """Joue un EvalDataset contre un pipeline et produit les métriques."""

    def __init__(
        self,
        *,
        retriever: HybridRetriever,
        generator: AnswerGenerator,
        reranker: RerankerProtocol | None = None,
        top_k: int = 5,
    ) -> None:
        self.retriever = retriever
        self.generator = generator
        self.reranker = reranker
        self.top_k = top_k

    def run(self, dataset: EvalDataset) -> tuple[list[ExampleResult], AggregateMetrics]:
        """Joue chaque exemple, retourne (résultats détaillés, métriques agrégées)."""
        results: list[ExampleResult] = []
        for ex in dataset.examples:
            answer, retrieved = self._run_example(ex)
            results.append(score_example(example=ex, answer=answer, retrieved=retrieved))
        return results, aggregate(results)

    def run_with_ragas(
        self,
        dataset: EvalDataset,
        *,
        llm_for_ragas: Any = None,
        embeddings_for_ragas: Any = None,
    ) -> tuple[list[ExampleResult], AggregateMetrics]:
        """Variante qui calcule en plus les métriques RAGAS (lent, requiert LLM)."""
        from src.evaluation.ragas_eval import (
            attach_ragas_scores_to_results,
            ragas_available,
            run_ragas,
        )

        results: list[ExampleResult] = []
        questions: list[str] = []
        answers: list[GeneratedAnswer] = []
        retrieved_lists: list[list[RetrievedChunk]] = []
        ground_truths: list[str | None] = []
        for ex in dataset.examples:
            answer, retrieved = self._run_example(ex)
            results.append(score_example(example=ex, answer=answer, retrieved=retrieved))
            questions.append(ex.question)
            answers.append(answer)
            retrieved_lists.append(retrieved)
            ground_truths.append(ex.ground_truth)

        if ragas_available():
            scores = run_ragas(
                questions,
                answers,
                retrieved_lists,
                ground_truths,
                llm=llm_for_ragas,
                embeddings=embeddings_for_ragas,
            )
            attach_ragas_scores_to_results(results, scores)
        else:
            logger.info("ragas.skipped", reason="not_installed")
        return results, aggregate(results)

    def _run_example(self, ex: EvalExample) -> tuple[GeneratedAnswer, list[RetrievedChunk]]:
        query = RetrievalQuery(
            query=ex.question,
            top_k=max(self.top_k * 3, 10),
            filters=dict(ex.filters),
            use_mmr=True,
            use_reranker=self.reranker is not None,
        )
        candidates = self.retriever.retrieve(query)
        if self.reranker is not None and candidates:
            candidates = self.reranker.rerank(ex.question, candidates, top_n=self.top_k)
        else:
            candidates = candidates[: self.top_k]

        answer = self.generator.generate(
            GenerationContext(
                question=ex.question,
                chunks=candidates,
                domain=AnswerDomain.GENERAL,
                max_chunks=self.top_k,
            )
        )
        return answer, candidates


def build_default_runner(
    *,
    embeddings: EmbeddingsProtocol,
    vector_store: ChromaVectorStore,
    bm25_index: BM25Index,
    llm: LLMProtocol,
    reranker: RerankerProtocol | None = None,
    use_evaluation: bool = True,
    top_k: int = 5,
) -> BenchmarkRunner:
    """Construit un runner à partir des composants déjà initialisés."""
    detector = HallucinationDetector(embeddings=embeddings) if use_evaluation else None
    generator = AnswerGenerator(llm=llm, evaluator=detector)
    retriever = HybridRetriever(
        embeddings=embeddings, vector_store=vector_store, bm25_index=bm25_index
    )
    return BenchmarkRunner(
        retriever=retriever,
        generator=generator,
        reranker=reranker,
        top_k=top_k,
    )


def export_report(
    *,
    dataset: EvalDataset,
    results: Iterable[ExampleResult],
    aggregated: AggregateMetrics,
    metadata: dict[str, Any] | None = None,
    out_dir: Path | None = None,
) -> Path:
    """Persiste un rapport JSON dans data/processed/benchmarks/."""
    out_dir = out_dir or (settings.processed_dir / "benchmarks")
    out_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    path = out_dir / f"{dataset.name}_{timestamp}.json"
    payload = {
        "timestamp": timestamp,
        "dataset": {"name": dataset.name, "description": dataset.description, "n": len(dataset)},
        "metadata": metadata or {},
        "aggregate": aggregated.to_dict(),
        "results": [r.model_dump() for r in results],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("benchmark.exported", path=str(path))
    return path
