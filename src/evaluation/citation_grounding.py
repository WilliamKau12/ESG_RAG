"""Citation grounding : chaque chiffre cité doit apparaître dans le chunk cité.

Approche déterministe (pas de modèle ML) :
1. On parcourt les phrases de la réponse.
2. Pour chaque phrase, on identifie les nombres + les marqueurs ``[N]`` qu'elle
   contient.
3. Pour chaque nombre, on vérifie qu'il est présent (sous une forme normalisée)
   dans le texte d'au moins un chunk cité — ou, à défaut, dans n'importe quel
   chunk fourni.
4. Le score global est le ratio de nombres trouvés dans les chunks cités.
"""

from __future__ import annotations

import re

from src.config.logging import get_logger
from src.evaluation.schemas import GroundingResult
from src.evaluation.text_utils import (
    extract_number_spans,
    number_in_text,
    split_sentences,
)
from src.retrieval.schemas import RetrievedChunk

logger = get_logger(__name__)

_CITATION_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


def _cited_indices_in_sentence(sentence: str) -> list[int]:
    out: list[int] = []
    for match in _CITATION_RE.finditer(sentence):
        for raw in match.group(1).split(","):
            try:
                out.append(int(raw.strip()))
            except ValueError:
                continue
    return out


def evaluate_grounding(
    answer: str,
    numbered_chunks: list[RetrievedChunk],
) -> tuple[list[GroundingResult], float]:
    """Vérifie chaque chiffre de la réponse contre les chunks cités.

    Returns:
        (results, score) où score = ratio des chiffres trouvés dans le ou les
        chunks cités. Si la réponse ne contient aucun chiffre, le score vaut
        ``1.0`` (pas de risque chiffré à valider).
    """
    sentences = split_sentences(answer)
    if not sentences or not numbered_chunks:
        return [], 1.0

    all_chunks_text = "\n".join(c.chunk.text for c in numbered_chunks)
    results: list[GroundingResult] = []

    for sentence in sentences:
        cited_ids = _cited_indices_in_sentence(sentence)
        cited_chunk_ids: list[str] = []
        cited_text_blocks: list[str] = []
        for cid in cited_ids:
            idx = cid - 1
            if 0 <= idx < len(numbered_chunks):
                cited_chunk_ids.append(numbered_chunks[idx].chunk.chunk_id)
                cited_text_blocks.append(numbered_chunks[idx].chunk.text)

        cited_text = "\n".join(cited_text_blocks)

        for raw, normalized, _, _ in extract_number_spans(sentence):
            # Ignore les nombres triviaux (1, 2 — souvent des numéros de citation eux-mêmes)
            if normalized in {"0", "1", "2", "3", "4", "5", "6", "7", "8", "9"} and len(raw) <= 1:
                continue
            in_cited = number_in_text(normalized, cited_text) if cited_text else False
            in_any = number_in_text(normalized, all_chunks_text)
            results.append(
                GroundingResult(
                    number_text=raw.strip(),
                    normalized=normalized,
                    cited_ids=cited_ids,
                    cited_chunk_ids=cited_chunk_ids,
                    found_in_cited=in_cited,
                    found_in_any_chunk=in_any,
                    sentence=sentence,
                )
            )

    if not results:
        return [], 1.0

    n_grounded_in_cited = sum(1 for r in results if r.found_in_cited)
    score = n_grounded_in_cited / len(results)
    return results, score
