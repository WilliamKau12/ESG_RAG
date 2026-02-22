"""Métriques d'évaluation custom (déterministes, sans LLM externe).

Couvre les besoins MVP :
- ``number_recall`` : ratio des nombres attendus présents dans la réponse
- ``keyword_recall`` : ratio des mots-clés attendus présents dans la réponse
- ``citation_validity`` : ratio de citations renvoyant à un chunk réel
- ``context_recall`` : ratio des mots-clés attendus trouvés dans les chunks récupérés
- ``decision_accuracy`` : la décision matche-t-elle le ``must_answer`` attendu
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

from pydantic import BaseModel, Field

from src.evaluation.dataset import EvalExample
from src.evaluation.text_utils import extract_numbers
from src.generation.schemas import GeneratedAnswer
from src.retrieval.schemas import RetrievedChunk

_KEYWORD_NORMALIZE_RE = re.compile(r"[^a-zà-ÿ0-9 ]+")


def _normalize(text: str) -> str:
    return _KEYWORD_NORMALIZE_RE.sub(" ", text.lower())


def _has_keyword(text: str, keyword: str) -> bool:
    return _normalize(keyword) in _normalize(text)


def number_recall(answer_text: str, expected: list[str]) -> float:
    if not expected:
        return 1.0
    nums_in_answer = set(extract_numbers(answer_text))
    return sum(1 for e in expected if e in nums_in_answer) / len(expected)


def keyword_recall(answer_text: str, expected: list[str]) -> float:
    if not expected:
        return 1.0
    return sum(1 for e in expected if _has_keyword(answer_text, e)) / len(expected)


def citation_validity(answer: GeneratedAnswer) -> float:
    """1.0 si toutes les citations utilisées sont valides, sinon le ratio."""
    invalid = (answer.metadata or {}).get("invalid_citation_ids") or []
    used = len(answer.citations) + len(invalid)
    if used == 0:
        return 1.0 if not answer.no_answer else 0.0
    return len(answer.citations) / used


def context_recall(chunks: list[RetrievedChunk], expected_keywords: list[str]) -> float:
    if not expected_keywords:
        return 1.0
    joined = "\n".join(c.chunk.text for c in chunks)
    return sum(1 for k in expected_keywords if _has_keyword(joined, k)) / len(expected_keywords)


def retrieval_hit(chunks: list[RetrievedChunk], expected_keywords: list[str]) -> float:
    """1.0 si AU MOINS un mot-clé attendu apparaît dans les chunks."""
    if not expected_keywords:
        return 1.0
    joined = "\n".join(c.chunk.text for c in chunks)
    return 1.0 if any(_has_keyword(joined, k) for k in expected_keywords) else 0.0


def decision_accuracy(answer: GeneratedAnswer, expected_must_answer: bool) -> float:
    """1.0 si la décision matche le must_answer attendu (refus vs réponse)."""
    answered = not answer.no_answer
    return 1.0 if answered == expected_must_answer else 0.0


# ============================== Agrégation ==============================


class ExampleResult(BaseModel):
    """Résultats détaillés d'une question évaluée."""

    question: str
    no_answer: bool = False
    confidence: float = 0.0
    decision: str = "accept"
    answer: str = ""

    number_recall: float = 0.0
    keyword_recall: float = 0.0
    citation_validity: float = 0.0
    context_recall: float = 0.0
    retrieval_hit: float = 0.0
    decision_accuracy: float = 0.0

    n_citations: int = 0
    hallucination_score: float | None = None

    ragas: dict[str, float] = Field(default_factory=dict)


@dataclass
class AggregateMetrics:
    """Moyennes des métriques sur l'ensemble du dataset."""

    n_examples: int = 0
    number_recall: float = 0.0
    keyword_recall: float = 0.0
    citation_validity: float = 0.0
    context_recall: float = 0.0
    retrieval_hit: float = 0.0
    decision_accuracy: float = 0.0
    avg_confidence: float = 0.0
    avg_hallucination: float = 0.0
    decision_counts: dict[str, int] = field(default_factory=dict)
    ragas: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "n_examples": self.n_examples,
            "number_recall": round(self.number_recall, 3),
            "keyword_recall": round(self.keyword_recall, 3),
            "citation_validity": round(self.citation_validity, 3),
            "context_recall": round(self.context_recall, 3),
            "retrieval_hit": round(self.retrieval_hit, 3),
            "decision_accuracy": round(self.decision_accuracy, 3),
            "avg_confidence": round(self.avg_confidence, 3),
            "avg_hallucination": round(self.avg_hallucination, 3),
            "decision_counts": self.decision_counts,
            "ragas": {k: round(v, 3) for k, v in self.ragas.items()},
        }


def score_example(
    *,
    example: EvalExample,
    answer: GeneratedAnswer,
    retrieved: list[RetrievedChunk],
) -> ExampleResult:
    """Calcule toutes les métriques pour un exemple."""
    return ExampleResult(
        question=example.question,
        no_answer=answer.no_answer,
        confidence=answer.confidence,
        decision=str(((answer.metadata or {}).get("hallucination_report") or {}).get("decision") or "n/a"),
        answer=answer.answer_with_sources or answer.answer,
        number_recall=number_recall(answer.answer, example.expected_numbers),
        keyword_recall=keyword_recall(answer.answer, example.expected_keywords),
        citation_validity=citation_validity(answer),
        context_recall=context_recall(retrieved, example.expected_chunks_contain),
        retrieval_hit=retrieval_hit(retrieved, example.expected_chunks_contain),
        decision_accuracy=decision_accuracy(answer, example.must_answer),
        n_citations=len(answer.citations),
        hallucination_score=answer.hallucination_score,
    )


def aggregate(results: list[ExampleResult]) -> AggregateMetrics:
    if not results:
        return AggregateMetrics()
    n = len(results)
    counts: Counter[str] = Counter(r.decision for r in results)
    halluc = [r.hallucination_score for r in results if r.hallucination_score is not None]
    ragas_keys: set[str] = set().union(*(r.ragas.keys() for r in results)) or set()
    ragas_avg: dict[str, float] = {}
    for k in ragas_keys:
        values = [r.ragas[k] for r in results if k in r.ragas]
        if values:
            ragas_avg[k] = sum(values) / len(values)
    return AggregateMetrics(
        n_examples=n,
        number_recall=sum(r.number_recall for r in results) / n,
        keyword_recall=sum(r.keyword_recall for r in results) / n,
        citation_validity=sum(r.citation_validity for r in results) / n,
        context_recall=sum(r.context_recall for r in results) / n,
        retrieval_hit=sum(r.retrieval_hit for r in results) / n,
        decision_accuracy=sum(r.decision_accuracy for r in results) / n,
        avg_confidence=sum(r.confidence for r in results) / n,
        avg_hallucination=(sum(halluc) / len(halluc)) if halluc else 0.0,
        decision_counts=dict(counts),
        ragas=ragas_avg,
    )
