"""Reranker basé sur un cross-encoder (BAAI/bge-reranker-base par défaut).

Le modèle est chargé paresseusement. Si le chargement échoue (offline ou
modèle indisponible), le reranker dégrade silencieusement vers un passe-plat
(``rerank`` renvoie les chunks tels quels) après log d'avertissement.
"""

from __future__ import annotations

from typing import Protocol

from src.config.logging import get_logger
from src.config.settings import settings
from src.retrieval.exceptions import RerankerError
from src.retrieval.schemas import RetrievalMethod, RetrievedChunk

logger = get_logger(__name__)


class RerankerProtocol(Protocol):
    def rerank(
        self, query: str, chunks: list[RetrievedChunk], top_n: int | None = None
    ) -> list[RetrievedChunk]: ...


class CrossEncoderReranker:
    """Re-rank un ensemble de candidats via un cross-encoder."""

    def __init__(
        self,
        model_name: str | None = None,
        device: str | None = None,
        graceful: bool = True,
    ) -> None:
        self.model_name = model_name or settings.reranker_model
        self.device = device or settings.embedding_device
        self.graceful = graceful
        self._model: object | None = None
        self._failed = False

    def _load_model(self) -> object | None:
        if self._model is not None or self._failed:
            return self._model
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            if self.graceful:
                logger.warning("reranker.import_failed", error=str(exc))
                self._failed = True
                return None
            raise RerankerError(str(exc)) from exc
        try:
            logger.info("reranker.load", model=self.model_name, device=self.device)
            self._model = CrossEncoder(self.model_name, device=self.device)
        except Exception as exc:
            if self.graceful:
                logger.warning("reranker.load_failed", error=str(exc))
                self._failed = True
                return None
            raise RerankerError(f"Échec de chargement du reranker: {exc}") from exc
        return self._model

    def rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        top_n: int | None = None,
    ) -> list[RetrievedChunk]:
        if not chunks:
            return []
        n = top_n or settings.reranker_top_n
        model = self._load_model()
        if model is None:
            return chunks[:n]

        pairs = [[query, c.chunk.text] for c in chunks]
        try:
            scores = model.predict(pairs, show_progress_bar=False)  # type: ignore[union-attr]
        except Exception as exc:
            if self.graceful:
                logger.warning("reranker.predict_failed", error=str(exc))
                return chunks[:n]
            raise RerankerError(f"Échec de prédiction: {exc}") from exc

        ranked = sorted(
            zip(chunks, scores, strict=False), key=lambda kv: float(kv[1]), reverse=True
        )[:n]
        return [
            RetrievedChunk(
                chunk=c.chunk,
                score=float(s),
                rank=i,
                method=RetrievalMethod.RERANKED,
                debug={**c.debug, "rerank_score": float(s), "previous_rank": c.rank},
            )
            for i, (c, s) in enumerate(ranked)
        ]


def get_reranker() -> RerankerProtocol:
    """Factory pour récupérer le reranker configuré."""
    return CrossEncoderReranker()
