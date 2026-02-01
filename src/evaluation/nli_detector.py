"""Détection d'hallucinations par inférence textuelle (NLI).

Pour chaque phrase de la réponse, on calcule la probabilité d'*entailment*
contre chaque chunk source utilisé. La phrase est considérée *supportée* si la
meilleure probabilité dépasse un seuil.

Modèle par défaut : ``MoritzLaurer/mDeBERTa-v3-base-mnli-xnli`` (multilingue).
Chargement paresseux ; fallback gracieux si le modèle est indisponible.
"""

from __future__ import annotations

import re
from typing import Protocol

from src.config.logging import get_logger
from src.config.settings import settings
from src.evaluation.exceptions import NLIModelError
from src.evaluation.schemas import NLILabel, SentenceEvidence
from src.evaluation.text_utils import extract_numbers, split_sentences
from src.retrieval.schemas import RetrievedChunk

logger = get_logger(__name__)

# Mapping standard des labels MNLI / XNLI
_LABEL_ORDER = [NLILabel.ENTAILMENT, NLILabel.NEUTRAL, NLILabel.CONTRADICTION]
_CITATION_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


class NLIScorerProtocol(Protocol):
    """Interface pour un scorer NLI (utile pour les tests / mocks)."""

    def score_pairs(self, pairs: list[tuple[str, str]]) -> list[dict[str, float]]: ...


class HuggingFaceNLI:
    """Wrapper transformers pour un modèle NLI multilingue."""

    def __init__(
        self,
        model_name: str | None = None,
        device: str | None = None,
        graceful: bool = True,
        max_length: int = 512,
    ) -> None:
        self.model_name = model_name or settings.nli_model
        self.device = device or settings.embedding_device
        self.graceful = graceful
        self.max_length = max_length
        self._tokenizer: object | None = None
        self._model: object | None = None
        self._failed = False
        # Mapping label -> index, déduit après chargement
        self._label_to_idx: dict[str, int] | None = None

    def _load(self) -> bool:
        if self._model is not None:
            return True
        if self._failed:
            return False
        try:
            from transformers import (  # type: ignore[import-not-found]
                AutoModelForSequenceClassification,
                AutoTokenizer,
            )
        except ImportError as exc:
            if self.graceful:
                logger.warning("nli.import_failed", error=str(exc))
                self._failed = True
                return False
            raise NLIModelError(str(exc)) from exc
        try:
            logger.info("nli.load", model=self.model_name, device=self.device)
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name
            )
            self._infer_label_mapping()
        except Exception as exc:
            if self.graceful:
                logger.warning("nli.load_failed", error=str(exc))
                self._failed = True
                return False
            raise NLIModelError(f"Échec de chargement NLI : {exc}") from exc
        return True

    def _infer_label_mapping(self) -> None:
        """Le mapping des labels varie selon les modèles. On le déduit du config."""
        if self._model is None:
            return
        config = getattr(self._model, "config", None)
        id2label = getattr(config, "id2label", None) if config else None
        mapping: dict[str, int] = {}
        if id2label:
            for idx, name in id2label.items():
                key = str(name).lower()
                if "entail" in key:
                    mapping["entailment"] = int(idx)
                elif "neutral" in key:
                    mapping["neutral"] = int(idx)
                elif "contrad" in key:
                    mapping["contradiction"] = int(idx)
        # fallback ordre standard si on n'a rien trouvé
        if "entailment" not in mapping:
            mapping = {"entailment": 0, "neutral": 1, "contradiction": 2}
        self._label_to_idx = mapping

    def score_pairs(self, pairs: list[tuple[str, str]]) -> list[dict[str, float]]:
        """Renvoie pour chaque (premise, hypothesis) un dict label -> probabilité."""
        if not pairs:
            return []
        if not self._load():
            # Fallback : scores neutres (ne pénalise pas)
            return [{l.value: 1.0 / 3 for l in _LABEL_ORDER} for _ in pairs]
        try:
            import torch  # type: ignore[import-not-found]
        except ImportError as exc:  # pragma: no cover
            raise NLIModelError("torch n'est pas installé") from exc

        premises = [p for p, _ in pairs]
        hypotheses = [h for _, h in pairs]
        try:
            inputs = self._tokenizer(  # type: ignore[union-attr]
                premises,
                hypotheses,
                truncation=True,
                padding=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            with torch.no_grad():
                logits = self._model(**inputs).logits  # type: ignore[union-attr]
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
        except Exception as exc:
            if self.graceful:
                logger.warning("nli.predict_failed", error=str(exc))
                return [{l.value: 1.0 / 3 for l in _LABEL_ORDER} for _ in pairs]
            raise NLIModelError(f"Erreur d'inférence NLI : {exc}") from exc

        out: list[dict[str, float]] = []
        mapping = self._label_to_idx or {"entailment": 0, "neutral": 1, "contradiction": 2}
        for row in probs:
            out.append(
                {
                    "entailment": float(row[mapping["entailment"]]),
                    "neutral": float(row[mapping["neutral"]]),
                    "contradiction": float(row[mapping["contradiction"]]),
                }
            )
        return out


# ---------------------- API haut-niveau ----------------------


def _sentence_has_citation(sentence: str) -> bool:
    return bool(_CITATION_RE.search(sentence))


def _sentence_cited_indices(sentence: str) -> list[int]:
    out: list[int] = []
    for match in _CITATION_RE.finditer(sentence):
        for raw in match.group(1).split(","):
            try:
                out.append(int(raw.strip()))
            except ValueError:
                continue
    return out


def evaluate_answer_nli(
    answer: str,
    numbered_chunks: list[RetrievedChunk],
    scorer: NLIScorerProtocol,
    *,
    entailment_threshold: float = 0.5,
) -> tuple[list[SentenceEvidence], float]:
    """Évalue chaque phrase de la réponse via NLI vs les chunks fournis.

    Returns:
        (evidence_per_sentence, global_nli_score) où le score global est la
        moyenne des `best_entailment_score` (avec poids x2 pour les phrases
        contenant des nombres).
    """
    sentences = split_sentences(answer)
    if not sentences or not numbered_chunks:
        return [], 0.0

    # Construction des paires (premise=chunk.text, hypothesis=sentence)
    pairs: list[tuple[str, str]] = []
    sent_chunk_indices: list[tuple[int, int]] = []
    for s_idx, sentence in enumerate(sentences):
        # Si la phrase cite explicitement [N], on évalue surtout vs ces chunks ;
        # sinon on évalue vs tous.
        cited_idx = [i - 1 for i in _sentence_cited_indices(sentence) if 0 < i <= len(numbered_chunks)]
        candidate_chunks = cited_idx if cited_idx else list(range(len(numbered_chunks)))
        for c_idx in candidate_chunks:
            pairs.append((numbered_chunks[c_idx].chunk.text, sentence))
            sent_chunk_indices.append((s_idx, c_idx))

    scores = scorer.score_pairs(pairs)

    # Agrège : pour chaque phrase, garde le meilleur entailment
    per_sentence: dict[int, tuple[float, int, dict[str, float]]] = {}
    for (s_idx, c_idx), probs in zip(sent_chunk_indices, scores, strict=False):
        ent = probs.get("entailment", 0.0)
        current = per_sentence.get(s_idx)
        if current is None or ent > current[0]:
            per_sentence[s_idx] = (ent, c_idx, probs)

    evidence: list[SentenceEvidence] = []
    weighted_total = 0.0
    weights = 0.0
    for s_idx, sentence in enumerate(sentences):
        best_ent, c_idx, probs = per_sentence.get(s_idx, (0.0, -1, {"entailment": 0.0}))
        label = max(probs, key=lambda k: probs[k])
        nli_label = NLILabel(label) if label in {l.value for l in NLILabel} else NLILabel.NEUTRAL
        has_nums = bool(extract_numbers(sentence))
        ev = SentenceEvidence(
            sentence=sentence,
            sentence_idx=s_idx,
            has_numbers=has_nums,
            has_citation=_sentence_has_citation(sentence),
            best_entailment_score=best_ent,
            best_chunk_id=numbered_chunks[c_idx].chunk.chunk_id if 0 <= c_idx < len(numbered_chunks) else None,
            nli_label=nli_label,
            is_supported=best_ent >= entailment_threshold,
        )
        evidence.append(ev)
        weight = 2.0 if has_nums else 1.0
        weighted_total += ev.best_entailment_score * weight
        weights += weight

    global_score = weighted_total / weights if weights > 0 else 0.0
    return evidence, global_score


def get_nli_scorer() -> NLIScorerProtocol:
    """Factory pour le scorer NLI configuré."""
    return HuggingFaceNLI()
