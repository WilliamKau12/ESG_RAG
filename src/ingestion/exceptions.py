"""Exceptions du module d'ingestion."""

from __future__ import annotations


class IngestionError(Exception):
    """Erreur générique d'ingestion."""


class PDFLoadError(IngestionError):
    """Le fichier PDF ne peut pas être ouvert ou lu."""


class EmptyDocumentError(IngestionError):
    """Le document ne contient pas de texte exploitable."""


class MetadataExtractionError(IngestionError):
    """Impossible d'extraire les métadonnées requises."""


class ChunkingError(IngestionError):
    """Erreur lors de la création des chunks."""
