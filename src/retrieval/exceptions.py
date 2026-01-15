"""Exceptions du module retrieval."""

from __future__ import annotations


class RetrievalError(Exception):
    """Erreur générique de retrieval."""


class EmbeddingError(RetrievalError):
    """Erreur lors du calcul d'embeddings."""


class VectorStoreError(RetrievalError):
    """Erreur d'interaction avec le vector store."""


class BM25Error(RetrievalError):
    """Erreur d'interaction avec l'index BM25."""


class RerankerError(RetrievalError):
    """Erreur du modèle de reranking."""
