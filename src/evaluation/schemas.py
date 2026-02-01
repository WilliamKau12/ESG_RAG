"""Modèles Pydantic pour l'évaluation et la détection d'hallucinations."""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class NLILabel(str, Enum):
    """Labels NLI standard."""

    ENTAILMENT = "entailment"
    NEUTRAL = "neutral"
    CONTRADICTION = "contradiction"


class Decision(str, Enum):
    """Décision finale du système face à une réponse."""

    ACCEPT = "accept"
    WARN = "warn"
    REJECT = "reject"


class SentenceEvidence(BaseModel):
    """Pour une phrase de la réponse, le meilleur support trouvé dans les sources."""

    model_config = ConfigDict(use_enum_values=True)

    sentence: str
    sentence_idx: int = Field(..., ge=0)
    has_numbers: bool = False
    has_citation: bool = False
    best_entailment_score: float = Field(..., ge=0.0, le=1.0)
    best_chunk_id: str | None = None
    nli_label: NLILabel = NLILabel.NEUTRAL
    is_supported: bool = False


class GroundingResult(BaseModel):
    """Vérification qu'un chiffre cité existe dans le chunk cité."""

    number_text: str               # extrait brut (ex: "12%", "4.2 milliards")
    normalized: str                # forme normalisée (ex: "12", "4.2")
    cited_ids: list[int] = Field(default_factory=list)
    cited_chunk_ids: list[str] = Field(default_factory=list)
    found_in_cited: bool = False
    found_in_any_chunk: bool = False
    sentence: str = ""


class ConsistencyResult(BaseModel):
    """Résultats de self-consistency entre N générations."""

    n_runs: int
    answers: list[str] = Field(default_factory=list)
    number_jaccard: float = Field(default=1.0, ge=0.0, le=1.0)
    avg_embedding_cosine: float = Field(default=1.0, ge=0.0, le=1.0)
    consistency_score: float = Field(default=1.0, ge=0.0, le=1.0)


class HallucinationReport(BaseModel):
    """Rapport synthétique produit par le HallucinationDetector."""

    model_config = ConfigDict(use_enum_values=True)

    # Scores [0, 1] — plus haut = plus fiable
    nli_score: float = Field(default=0.0, ge=0.0, le=1.0)
    grounding_score: float = Field(default=0.0, ge=0.0, le=1.0)
    consistency_score: float = Field(default=1.0, ge=0.0, le=1.0)

    # Score combiné de confiance et son inverse (hallucination)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    hallucination_score: float = Field(default=0.0, ge=0.0, le=1.0)

    decision: Decision = Decision.ACCEPT
    reasons: list[str] = Field(default_factory=list)
    suspicious_passages: list[str] = Field(default_factory=list)

    sentence_evidence: list[SentenceEvidence] = Field(default_factory=list)
    grounding_results: list[GroundingResult] = Field(default_factory=list)
    consistency: ConsistencyResult | None = None

    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def decision_label(self) -> Literal["accept", "warn", "reject"]:
        return self.decision.value if isinstance(self.decision, Decision) else self.decision  # type: ignore[return-value]
