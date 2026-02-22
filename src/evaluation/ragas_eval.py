"""Wrapper RAGAS optionnel.

RAGAS calcule des métriques (faithfulness, answer_relevancy, context_precision,
context_recall) en interrogeant un LLM et un modèle d'embeddings. Ces appels
peuvent être coûteux ; cette intégration est donc :

- **optionnelle** : si ``ragas`` ou ``datasets`` ne sont pas installés, on
  renvoie un dict vide sans casser le benchmark.
- **isolée** : pas d'import au top-level du package ``evaluation``.
"""

from __future__ import annotations

from typing import Any

from src.config.logging import get_logger
from src.evaluation.metrics import ExampleResult
from src.generation.schemas import GeneratedAnswer
from src.retrieval.schemas import RetrievedChunk

logger = get_logger(__name__)


def _import_ragas() -> tuple[Any, Any] | None:
    try:
        from datasets import Dataset  # type: ignore[import-not-found]
        from ragas import evaluate  # type: ignore[import-not-found]
    except ImportError:
        return None
    return Dataset, evaluate


def _default_metrics() -> list[Any]:
    try:
        from ragas.metrics import (  # type: ignore[import-not-found]
            answer_relevancy,
            context_precision,
            context_recall,
            faithfulness,
        )
    except ImportError:
        return []
    return [faithfulness, answer_relevancy, context_precision, context_recall]


def ragas_available() -> bool:
    return _import_ragas() is not None


def run_ragas(
    questions: list[str],
    answers: list[GeneratedAnswer],
    retrieved: list[list[RetrievedChunk]],
    ground_truths: list[str | None],
    *,
    llm: Any | None = None,
    embeddings: Any | None = None,
) -> dict[str, float]:
    """Évalue un batch (question, réponse, contextes, ground_truth) via RAGAS.

    Renvoie un dict {metric_name: score moyen}. Si RAGAS n'est pas disponible ou
    si l'évaluation échoue, renvoie ``{}`` et log un warning.
    """
    if not (questions and answers and retrieved):
        return {}
    imported = _import_ragas()
    if imported is None:
        logger.warning("ragas.unavailable", reason="ragas/datasets non installés (extras `eval`)")
        return {}
    Dataset, evaluate = imported
    metrics = _default_metrics()
    if not metrics:
        return {}

    rows = {
        "question": questions,
        "answer": [a.answer or "" for a in answers],
        "contexts": [[c.chunk.text for c in chunks] for chunks in retrieved],
        "ground_truth": [gt or "" for gt in ground_truths],
    }
    try:
        ds = Dataset.from_dict(rows)
        result = evaluate(
            ds,
            metrics=metrics,
            llm=llm,
            embeddings=embeddings,
            raise_exceptions=False,
        )
    except Exception as exc:
        logger.warning("ragas.evaluate_failed", error=str(exc))
        return {}
    try:
        return {k: float(v) for k, v in dict(result).items() if isinstance(v, (int, float))}
    except Exception:
        return {}


def attach_ragas_scores_to_results(
    results: list[ExampleResult],
    ragas_scores: dict[str, float],
) -> None:
    """Copie les scores RAGAS moyens dans chaque ExampleResult (best-effort)."""
    if not ragas_scores:
        return
    for r in results:
        r.ragas.update(ragas_scores)
