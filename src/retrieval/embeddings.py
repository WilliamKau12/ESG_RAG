"""Wrapper d'embeddings compatible avec l'interface LangChain.

Spécialisé pour les modèles E5 (intfloat/multilingual-e5-*) qui exigent les
préfixes ``"passage: "`` pour les passages indexés et ``"query: "`` pour les
requêtes. Les vecteurs sont L2-normalisés (cosine search).
"""

from __future__ import annotations

from typing import Protocol

from langchain_core.embeddings import Embeddings

from src.config.logging import get_logger
from src.config.settings import settings
from src.retrieval.exceptions import EmbeddingError

logger = get_logger(__name__)


class EmbeddingsProtocol(Protocol):
    """Interface minimale qu'attend le retriever (compatible LangChain)."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


def _is_e5_model(model_name: str) -> bool:
    return "e5" in model_name.lower()


class HuggingFaceE5Embeddings(Embeddings):
    """Embeddings sentence-transformers avec préfixes E5 et normalization.

    Le modèle est chargé paresseusement (à la première utilisation).
    """

    def __init__(
        self,
        model_name: str | None = None,
        device: str | None = None,
        normalize: bool = True,
        batch_size: int = 16,
    ) -> None:
        self.model_name = model_name or settings.embedding_model
        self.device = device or settings.embedding_device
        self.normalize = normalize
        self.batch_size = batch_size
        self._is_e5 = _is_e5_model(self.model_name)
        self._model: object | None = None

    def _load_model(self) -> object:
        if self._model is not None:
            return self._model
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover
            raise EmbeddingError("sentence-transformers n'est pas installé") from exc
        logger.info(
            "embeddings.load",
            model=self.model_name,
            device=self.device,
            is_e5=self._is_e5,
        )
        try:
            self._model = SentenceTransformer(self.model_name, device=self.device)
        except Exception as exc:
            raise EmbeddingError(f"Échec de chargement du modèle '{self.model_name}': {exc}") from exc
        return self._model

    @property
    def dimension(self) -> int:
        """Dimension des vecteurs produits (chargement paresseux)."""
        model = self._load_model()
        return int(model.get_sentence_embedding_dimension())  # type: ignore[union-attr]

    def _encode(self, texts: list[str]) -> list[list[float]]:
        model = self._load_model()
        try:
            vectors = model.encode(  # type: ignore[union-attr]
                texts,
                batch_size=self.batch_size,
                normalize_embeddings=self.normalize,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        except Exception as exc:
            raise EmbeddingError(f"Erreur d'encodage: {exc}") from exc
        return [vec.tolist() for vec in vectors]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        prepped = [f"passage: {t}" for t in texts] if self._is_e5 else texts
        return self._encode(prepped)

    def embed_query(self, text: str) -> list[float]:
        prepped = f"query: {text}" if self._is_e5 else text
        return self._encode([prepped])[0]


def get_embeddings() -> EmbeddingsProtocol:
    """Factory : retourne l'implémentation d'embeddings configurée."""
    return HuggingFaceE5Embeddings()
