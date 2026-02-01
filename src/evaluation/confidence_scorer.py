"""Combinaison des scores en une décision finale.

Score final = combinaison pondérée des trois mécanismes :
- NLI (entailment moyen sur les phrases) — défaut 0.40
- Citation grounding (ratio de chiffres trouvés dans les chunks cités) — 0.40
- Self-consistency (cohérence inter-runs) — 0.20

Décision :
- ``reject`` si confidence < seuil (par défaut ``settings.confidence_threshold``)
- ``warn``   si la confiance est faible mais > seuil OU s'il existe au moins
  une phrase avec hallucination_score élevé
- ``accept`` sinon
"""

from __future__ import annotations

from dataclasses import dataclass

from src.config.logging import get_logger
from src.config.settings import settings
from src.evaluation.schemas import (
    ConsistencyResult,
    Decision,
    GroundingResult,
    HallucinationReport,
    SentenceEvidence,
)

logger = get_logger(__name__)


@dataclass(frozen=True)
class ScoreWeights:
    nli: float = 0.40
    grounding: float = 0.40
    consistency: float = 0.20

    def normalized(self) -> tuple[float, float, float]:
        s = self.nli + self.grounding + self.consistency
        if s <= 0:
            return (1 / 3, 1 / 3, 1 / 3)
        return (self.nli / s, self.grounding / s, self.consistency / s)


def _build_suspicious_passages(
    evidence: list[SentenceEvidence],
    grounding: list[GroundingResult],
    *,
    nli_threshold: float,
) -> list[str]:
    suspicious: list[str] = []
    sentences_with_problem: set[str] = set()
    for ev in evidence:
        if ev.has_numbers and ev.best_entailment_score < nli_threshold:
            sentences_with_problem.add(ev.sentence)
    for g in grounding:
        if not g.found_in_cited and g.sentence:
            sentences_with_problem.add(g.sentence)
    suspicious.extend(sorted(sentences_with_problem))
    return suspicious


def build_report(
    *,
    sentence_evidence: list[SentenceEvidence],
    nli_score: float,
    grounding_results: list[GroundingResult],
    grounding_score: float,
    consistency: ConsistencyResult | None,
    weights: ScoreWeights | None = None,
    confidence_threshold: float | None = None,
    nli_threshold: float = 0.5,
    hallucination_threshold: float | None = None,
) -> HallucinationReport:
    """Combine les sous-scores en un `HallucinationReport`."""
    weights = weights or ScoreWeights()
    confidence_threshold = (
        confidence_threshold
        if confidence_threshold is not None
        else settings.confidence_threshold
    )
    hallucination_threshold = (
        hallucination_threshold
        if hallucination_threshold is not None
        else settings.hallucination_threshold
    )

    consistency_score = consistency.consistency_score if consistency else 1.0

    w_nli, w_grd, w_cons = weights.normalized()
    confidence = w_nli * nli_score + w_grd * grounding_score + w_cons * consistency_score
    confidence = max(0.0, min(1.0, confidence))
    hallucination_score = 1.0 - confidence

    suspicious = _build_suspicious_passages(
        sentence_evidence, grounding_results, nli_threshold=nli_threshold
    )

    reasons: list[str] = []
    if nli_score < nli_threshold:
        reasons.append(f"NLI faible ({nli_score:.2f} < {nli_threshold})")
    if grounding_score < 0.7:
        reasons.append(f"Grounding chiffré incomplet ({grounding_score:.2f})")
    if consistency and consistency.consistency_score < 0.6:
        reasons.append(
            f"Self-consistency basse ({consistency.consistency_score:.2f})"
        )
    if suspicious:
        reasons.append(f"{len(suspicious)} passage(s) non supporté(s)")

    if confidence < confidence_threshold:
        decision = Decision.REJECT
    elif hallucination_score >= hallucination_threshold or suspicious:
        decision = Decision.WARN
    else:
        decision = Decision.ACCEPT

    return HallucinationReport(
        nli_score=nli_score,
        grounding_score=grounding_score,
        consistency_score=consistency_score,
        confidence=confidence,
        hallucination_score=hallucination_score,
        decision=decision,
        reasons=reasons,
        suspicious_passages=suspicious,
        sentence_evidence=sentence_evidence,
        grounding_results=grounding_results,
        consistency=consistency,
        metadata={
            "weights": {"nli": w_nli, "grounding": w_grd, "consistency": w_cons},
            "thresholds": {
                "confidence": confidence_threshold,
                "hallucination": hallucination_threshold,
                "nli": nli_threshold,
            },
        },
    )
