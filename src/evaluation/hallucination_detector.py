"""Orchestrateur principal de la détection d'hallucinations.

Combine les trois mécanismes (NLI, citation grounding, self-consistency) en
un unique `HallucinationReport`.
"""

from __future__ import annotations

from src.config.logging import get_logger
from src.config.settings import settings
from src.evaluation.citation_grounding import evaluate_grounding
from src.evaluation.confidence_scorer import ScoreWeights, build_report
from src.evaluation.nli_detector import (
    NLIScorerProtocol,
    evaluate_answer_nli,
    get_nli_scorer,
)
from src.evaluation.schemas import ConsistencyResult, HallucinationReport
from src.evaluation.self_consistency import (
    GenerationFn,
    evaluate_self_consistency,
    generate_n_answers,
)
from src.retrieval.embeddings import EmbeddingsProtocol
from src.retrieval.schemas import RetrievedChunk

logger = get_logger(__name__)


class HallucinationDetector:
    """Évalue une réponse générée et produit un rapport complet."""

    def __init__(
        self,
        nli_scorer: NLIScorerProtocol | None = None,
        embeddings: EmbeddingsProtocol | None = None,
        weights: ScoreWeights | None = None,
        nli_entailment_threshold: float = 0.5,
    ) -> None:
        self._nli_scorer = nli_scorer
        self._embeddings = embeddings
        self.weights = weights or ScoreWeights()
        self.nli_entailment_threshold = nli_entailment_threshold

    @property
    def nli_scorer(self) -> NLIScorerProtocol:
        if self._nli_scorer is None:
            self._nli_scorer = get_nli_scorer()
        return self._nli_scorer

    def evaluate(
        self,
        answer_text: str,
        numbered_chunks: list[RetrievedChunk],
        *,
        consistency: ConsistencyResult | None = None,
    ) -> HallucinationReport:
        """Pipeline d'évaluation à partir d'une réponse texte et de ses sources.

        Args:
            answer_text: réponse brute du LLM (avec marqueurs ``[N]``).
            numbered_chunks: chunks dans l'ordre de numérotation utilisée.
            consistency: si la self-consistency a déjà été calculée en amont
                (par ex. en partageant des appels LLM), on la passe ici pour
                éviter de la recalculer.
        """
        sentence_evidence, nli_score = evaluate_answer_nli(
            answer_text,
            numbered_chunks,
            self.nli_scorer,
            entailment_threshold=self.nli_entailment_threshold,
        )

        grounding_results, grounding_score = evaluate_grounding(
            answer_text, numbered_chunks
        )

        report = build_report(
            sentence_evidence=sentence_evidence,
            nli_score=nli_score,
            grounding_results=grounding_results,
            grounding_score=grounding_score,
            consistency=consistency,
            weights=self.weights,
            nli_threshold=self.nli_entailment_threshold,
        )
        logger.info(
            "hallucination.evaluated",
            nli=nli_score,
            grounding=grounding_score,
            consistency=consistency.consistency_score if consistency else None,
            confidence=report.confidence,
            decision=report.decision_label,
        )
        return report

    def run_self_consistency(
        self,
        prompt: str,
        generate: GenerationFn,
        *,
        n: int | None = None,
    ) -> ConsistencyResult:
        """Génère N réponses et calcule leur cohérence."""
        n = n if n is not None else settings.hallucination_self_consistency_n
        answers = generate_n_answers(prompt, generate, n=n)
        return evaluate_self_consistency(answers, embeddings=self._embeddings)
