"""Exceptions du module generation."""

from __future__ import annotations


class GenerationError(Exception):
    """Erreur générique de génération."""


class LLMUnavailableError(GenerationError):
    """Le LLM (Ollama) n'est pas joignable."""


class LLMTimeoutError(GenerationError):
    """Le LLM a dépassé le délai imparti."""


class CitationError(GenerationError):
    """Erreur dans le traitement / la validation des citations."""
