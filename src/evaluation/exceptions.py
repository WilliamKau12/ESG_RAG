"""Exceptions du module evaluation."""

from __future__ import annotations


class EvaluationError(Exception):
    """Erreur générique d'évaluation."""


class NLIModelError(EvaluationError):
    """Erreur du modèle NLI."""


class ConsistencyError(EvaluationError):
    """Erreur lors du calcul de self-consistency."""
