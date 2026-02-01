"""Utilitaires de traitement de texte pour l'évaluation : phrases, nombres."""

from __future__ import annotations

import re

# Split phrases : ., !, ? suivi d'espace, EOL ou EOF.
# On évite de couper sur "M.", "S.A.", etc. en exigeant un espace ensuite.
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])(?=\s|$)")

# Pattern d'un nombre potentiellement avec unité financière/ESG
_NUMBER_RE = re.compile(
    r"-?\d[\d\s ,. ]*\d|\d",
    re.UNICODE,
)
# Combine number + unit/suffix
_NUMBER_WITH_UNIT_RE = re.compile(
    r"(?P<num>-?\d[\d\s ,. ]*\d|\d)"
    r"(?:\s*(?P<unit>%|\bM€|\bMd€|\bMds€|\bMrd€|\bMrds€|\bUSD|\bEUR|\bGBP|"
    r"\btCO2(?:eq)?|\bMWh|\bGWh|\bTWh|\bmillions?|\bmilliards?|\bbillions?|\bmillion|\bbillion))?",
    re.UNICODE,
)


def split_sentences(text: str, min_len: int = 10) -> list[str]:
    """Split simple en phrases. Filtre les fragments trop courts."""
    if not text:
        return []
    raw = [s.strip() for s in _SENT_SPLIT_RE.split(text) if s.strip()]
    # Concat les fragments suspectement courts (probables abréviations isolées)
    out: list[str] = []
    buffer = ""
    for s in raw:
        if len(s) < min_len:
            buffer = (buffer + " " + s).strip()
            continue
        if buffer:
            out.append((buffer + " " + s).strip())
            buffer = ""
        else:
            out.append(s)
    if buffer:
        if out:
            out[-1] = (out[-1] + " " + buffer).strip()
        else:
            out.append(buffer)
    return out


def normalize_number(text: str) -> str:
    """Normalise un nombre pour comparaison (formats FR/EN/scientifique).

    "1 234,56 €" -> "1234.56"
    "12 %"       -> "12"
    "4.2 milliards" -> "4.2"
    """
    if not text:
        return ""
    s = text.strip()
    # retire toutes les espaces (normales / fines / insécables)
    s = re.sub(r"[\s ]", "", s)
    # virgule décimale FR -> point
    s = re.sub(r"(?<=\d),(?=\d)", ".", s)
    # extrait le premier groupe numérique (peut être négatif, décimal)
    m = re.search(r"-?\d+(?:\.\d+)?", s)
    return m.group(0) if m else ""


def extract_numbers(text: str) -> list[str]:
    """Renvoie les nombres uniques (forme normalisée) présents dans le texte."""
    found = []
    seen: set[str] = set()
    for match in _NUMBER_WITH_UNIT_RE.finditer(text):
        num = match.group("num")
        norm = normalize_number(num)
        if norm and norm not in seen:
            seen.add(norm)
            found.append(norm)
    return found


def extract_number_spans(text: str) -> list[tuple[str, str, int, int]]:
    """Renvoie ``(raw, normalized, start, end)`` pour chaque nombre trouvé."""
    out: list[tuple[str, str, int, int]] = []
    for match in _NUMBER_WITH_UNIT_RE.finditer(text):
        raw = match.group(0)
        norm = normalize_number(match.group("num"))
        if norm:
            out.append((raw, norm, match.start(), match.end()))
    return out


def number_in_text(normalized_number: str, haystack: str) -> bool:
    """Vrai si le nombre normalisé apparaît dans `haystack` (toutes les formes)."""
    if not normalized_number:
        return False
    candidates = extract_numbers(haystack)
    if normalized_number in candidates:
        return True
    # Tolérance pour entiers : "12" ~ "12.0"
    try:
        target = float(normalized_number)
    except ValueError:
        return False
    for cand in candidates:
        try:
            if float(cand) == target:
                return True
        except ValueError:
            continue
    return False
