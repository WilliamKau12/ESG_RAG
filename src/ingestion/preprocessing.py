"""Nettoyage de texte et de tables financières."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable

# Hyphen wrap : "infor-\nmation" -> "information"
_HYPHEN_WRAP_RE = re.compile(r"(\w)-\n(\w)")
# Fin de ligne dans un paragraphe : remplacée par espace
_SOFT_NEWLINE_RE = re.compile(r"(?<![\n.:;!?])\n(?!\n)")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_MULTI_BLANK_LINES_RE = re.compile(r"\n{3,}")
# Numéro de page isolé sur une ligne (1, 12, 123…)
_ISOLATED_PAGE_NUM_RE = re.compile(r"(?m)^\s*\d{1,4}\s*$")
# Espaces avant ponctuation FR ("mot ." -> "mot.")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([,.;:!?])")
# Caractères de contrôle
_CTRL_RE = re.compile(r"[\x00-\x08\x0b-\x0c\x0e-\x1f]")


def clean_text(text: str) -> str:
    """Nettoie un bloc de texte issu d'un PDF.

    - Supprime les coupures de mots en fin de ligne.
    - Recolle les retours à la ligne intra-paragraphe.
    - Supprime les espaces multiples et lignes vides en excès.
    - Supprime les numéros de page isolés et caractères de contrôle.
    """
    if not text:
        return ""
    text = _CTRL_RE.sub("", text)
    text = _HYPHEN_WRAP_RE.sub(r"\1\2", text)
    text = _SOFT_NEWLINE_RE.sub(" ", text)
    text = _ISOLATED_PAGE_NUM_RE.sub("", text)
    text = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", text)
    text = _MULTI_SPACE_RE.sub(" ", text)
    text = _MULTI_BLANK_LINES_RE.sub("\n\n", text)
    return text.strip()


def remove_repeated_headers_footers(
    pages_text: list[str],
    min_occurrence_ratio: float = 0.6,
    n_lines: int = 3,
) -> list[str]:
    """Supprime les en-têtes/pieds de page récurrents.

    Args:
        pages_text: texte par page.
        min_occurrence_ratio: seuil minimal de présence d'une ligne pour être considérée
            comme un header/footer (entre 0 et 1).
        n_lines: nombre de lignes à examiner en haut et en bas de chaque page.

    Returns:
        Pages nettoyées.
    """
    if len(pages_text) < 3:
        return pages_text

    threshold = max(2, int(len(pages_text) * min_occurrence_ratio))
    candidates: Counter[str] = Counter()

    for page in pages_text:
        lines = [line.strip() for line in page.splitlines() if line.strip()]
        # Union des n premières et n dernières lignes (pas de double comptage)
        boundary_lines = set(lines[:n_lines]) | set(lines[-n_lines:])
        for line in boundary_lines:
            if 3 <= len(line) <= 120:
                candidates[line] += 1

    repeated = {line for line, count in candidates.items() if count >= threshold}
    if not repeated:
        return pages_text

    cleaned: list[str] = []
    for page in pages_text:
        new_lines = [line for line in page.splitlines() if line.strip() not in repeated]
        cleaned.append("\n".join(new_lines))
    return cleaned


def normalize_number(cell: str) -> str:
    """Normalise un nombre dans une cellule de table financière.

    - Remplace les espaces fines/insécables par rien dans les nombres ("1 234" -> "1234").
    - Remplace la virgule décimale FR par un point quand elle est entourée de chiffres.
    - Conserve les symboles monétaires.
    """
    if not cell:
        return ""
    s = cell.strip()
    # Espaces (fines, insécables, normaux) entre chiffres -> retirer
    s = re.sub(r"(?<=\d)[\s  ](?=\d{3}\b)", "", s)
    # Virgule décimale FR -> point
    s = re.sub(r"(?<=\d),(?=\d)", ".", s)
    return s


def clean_table(table: list[list[str | None]]) -> list[list[str]]:
    """Nettoie une table extraite par pdfplumber.

    - Remplace None par "".
    - Trim chaque cellule.
    - Normalise les nombres.
    - Supprime les lignes entièrement vides.
    """
    cleaned: list[list[str]] = []
    for row in table:
        new_row = [normalize_number((cell or "").strip()) for cell in row]
        if any(cell for cell in new_row):
            cleaned.append(new_row)
    return cleaned


def table_to_markdown(table: list[list[str]]) -> str:
    """Convertit une table 2D en markdown GFM. Première ligne = en-têtes."""
    if not table:
        return ""
    header = table[0]
    width = len(header)
    body = [row + [""] * (width - len(row)) if len(row) < width else row[:width] for row in table[1:]]

    def fmt(row: Iterable[str]) -> str:
        return "| " + " | ".join(c.replace("\n", " ").replace("|", "\\|") for c in row) + " |"

    lines = [fmt(header), "| " + " | ".join(["---"] * width) + " |"]
    lines.extend(fmt(row) for row in body)
    return "\n".join(lines)
