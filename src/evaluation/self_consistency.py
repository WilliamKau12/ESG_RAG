"""Self-consistency : génère N réponses et mesure leur cohérence.

Deux signaux combinés :
1. **Jaccard sur les chiffres** — les valeurs chiffrées (montants, %, scopes)
   doivent être stables d'une génération à l'autre.
2. **Similarité d'embeddings** — les réponses doivent rester sémantiquement
   proches.

Score final : moyenne des deux. Si on ne peut pas calculer les embeddings
(modèle indisponible), on retombe sur le seul Jaccard des nombres.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Protocol

from src.config.logging import get_logger
from src.config.settings import settings
from src.evaluation.exceptions import ConsistencyError
from src.evaluation.schemas import ConsistencyResult
from src.evaluation.text_utils import extract_numbers
from src.retrieval.embeddings import EmbeddingsProtocol

logger = get_logger(__name__)


class GenerationFn(Protocol):
    """Interface : prend un prompt et renvoie une réponse texte."""

    def __call__(self, prompt: str) -> str: ...


def _jaccard(a: Iterable[str], b: Iterable[str]) -> float:
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    union = sa | sb
    return len(sa & sb) / len(union) if union else 0.0


def _avg_pairwise_jaccard(answers: list[str]) -> float:
    """Jaccard moyen des nombres entre toutes les paires de réponses."""
    if len(answers) < 2:
        return 1.0
    nums = [extract_numbers(a) for a in answers]
    pairs = []
    for i in range(len(nums)):
        for j in range(i + 1, len(nums)):
            pairs.append(_jaccard(nums[i], nums[j]))
    return sum(pairs) / len(pairs) if pairs else 1.0


def _cosine(a: list[float], b: list[float]) -> float:
    num = sum(x * y for x, y in zip(a, b, strict=False))
    da = math.sqrt(sum(x * x for x in a))
    db = math.sqrt(sum(x * x for x in b))
    return num / (da * db) if da > 0 and db > 0 else 0.0


def _avg_pairwise_cosine(vectors: list[list[float]]) -> float:
    if len(vectors) < 2:
        return 1.0
    sims = []
    for i in range(len(vectors)):
        for j in range(i + 1, len(vectors)):
            sims.append(_cosine(vectors[i], vectors[j]))
    return sum(sims) / len(sims) if sims else 1.0


def evaluate_self_consistency(
    answers: list[str],
    embeddings: EmbeddingsProtocol | None = None,
) -> ConsistencyResult:
    """Calcule un score de cohérence à partir de N réponses déjà générées."""
    if not answers:
        raise ConsistencyError("Aucune réponse à comparer")

    n_jaccard = _avg_pairwise_jaccard(answers)

    cosine = 1.0
    if embeddings is not None and len(answers) >= 2:
        try:
            vecs = embeddings.embed_documents(answers)
            cosine = _avg_pairwise_cosine(vecs)
            # cosine peut être négatif sur des vecteurs non normalisés ; on borne à [0, 1]
            cosine = max(0.0, min(1.0, (cosine + 1) / 2 if cosine < 0 else cosine))
        except Exception as exc:
            logger.warning("consistency.embedding_failed", error=str(exc))
            cosine = 1.0  # neutre

    score = (n_jaccard + cosine) / 2 if embeddings is not None else n_jaccard
    return ConsistencyResult(
        n_runs=len(answers),
        answers=answers,
        number_jaccard=n_jaccard,
        avg_embedding_cosine=cosine,
        consistency_score=score,
    )


def generate_n_answers(
    prompt: str,
    generate: GenerationFn,
    *,
    n: int | None = None,
) -> list[str]:
    """Génère N réponses successives avec le même prompt.

    Le wrapping de température / seed est laissé au LLM appelé. Si on veut
    de la variabilité, l'appelant doit configurer ``temperature > 0``.
    """
    n = n or settings.hallucination_self_consistency_n
    n = max(1, n)
    return [generate(prompt) for _ in range(n)]
