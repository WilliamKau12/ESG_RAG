"""Extraction des métadonnées sémantiques d'un rapport.

Les heuristiques visent les rapports financiers (10-K, URD, annual report)
et ESG (CSR, durabilité, DPEF, GRI, CDP) en français et en anglais.
"""

from __future__ import annotations

import re
from collections import Counter

from langdetect import DetectorFactory, LangDetectException, detect

from src.config.logging import get_logger
from src.ingestion.schemas import (
    DocumentMetadata,
    DocumentType,
    RawDocument,
    ReportLanguage,
)

# Reproductibilité de langdetect
DetectorFactory.seed = 0

logger = get_logger(__name__)

# Combien de pages utiliser comme "tête" du document pour les heuristiques.
HEAD_PAGES = 5

# ----------------- Patterns -----------------

# Suffixes juridiques utilisés pour repérer un nom d'entreprise
_COMPANY_SUFFIXES = (
    r"S\.?A\.?",            # SA / S.A.
    r"S\.?A\.?S\.?",        # SAS
    r"S\.?A\.?R\.?L\.?",    # SARL
    r"SE",
    r"PLC",
    r"Inc\.?",
    r"Corp\.?",
    r"Corporation",
    r"Group(?:e)?",
    r"Holdings?",
    r"N\.?V\.?",
    r"AG",
    r"GmbH",
    r"Ltd\.?",
    r"Limited",
    r"Co\.?",
    r"Company",
)
_COMPANY_SUFFIX_RE = re.compile(
    r"\b([A-Z][A-Za-zÀ-ÿ&'\-\.\s]{2,40}?\s+(?:" + "|".join(_COMPANY_SUFFIXES) + r"))\b"
)

_FISCAL_YEAR_RES = [
    re.compile(r"(?:exercice|fiscal\s+year|year\s+ended|année|annual\s+report)\D{0,20}(20\d{2})", re.I),
    re.compile(r"(?:rapport|report)[^.\n]{0,40}(20\d{2})", re.I),
    re.compile(r"\b(20\d{2})[^.\n]{0,15}(?:annual report|rapport annuel|integrated report|universal registration document)", re.I),
]

_CURRENCY_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bEUR\b|€|euros?\b", re.I), "EUR"),
    (re.compile(r"\bUSD\b|US\$|U\.S\. dollars?", re.I), "USD"),
    (re.compile(r"\bGBP\b|£|pounds? sterling", re.I), "GBP"),
    (re.compile(r"\bCHF\b|swiss francs?", re.I), "CHF"),
    (re.compile(r"\bJPY\b|¥|yens?", re.I), "JPY"),
]

# Mots-clés pour distinguer financier vs ESG
_ESG_KEYWORDS = (
    "esg", "csr", "rse",
    "durabilité", "durable", "sustainability", "sustainable",
    "scope 1", "scope 2", "scope 3",
    "scope 1", "scope 2", "scope 3",
    "gri", "sasb", "tcfd", "cdp",
    "déclaration de performance extra-financière", "dpef",
    "extra-financière", "extra-financial",
    "carbone", "carbon footprint", "ges ", " ghg",
    "climat", "climate", "biodiversit",
    "diversit", "inclusion", "droits humains", "human rights",
)
_FINANCIAL_KEYWORDS = (
    "10-k", "10-q", "20-f", "form 10",
    "comptes consolidés", "consolidated financial statements",
    "résultat opérationnel", "operating income",
    "chiffre d'affaires", "revenue", "ebitda", "ebit",
    "bilan", "balance sheet",
    "document d'enregistrement universel", "universal registration document", "urd ",
    "annual report", "rapport annuel",
    "earnings per share", "bénéfice par action",
    "rapport de gestion", "management discussion",
)


def _extract_head_text(doc: RawDocument, n_pages: int = HEAD_PAGES) -> str:
    """Texte concaténé des n premières pages (sans tables)."""
    return "\n\n".join(p.text for p in doc.pages[:n_pages] if p.text)


def _extract_full_text_sample(doc: RawDocument, max_chars: int = 50_000) -> str:
    """Échantillon du document complet (utile pour devise / type)."""
    parts: list[str] = []
    total = 0
    for p in doc.pages:
        if not p.text:
            continue
        parts.append(p.text)
        total += len(p.text)
        if total >= max_chars:
            break
    return "\n".join(parts)


def detect_language(text: str) -> ReportLanguage:
    """Détecte la langue principale (FR/EN/Other)."""
    sample = text[:5000].strip()
    if not sample:
        return ReportLanguage.OTHER
    try:
        code = detect(sample)
    except LangDetectException:
        return ReportLanguage.OTHER
    if code == "fr":
        return ReportLanguage.FR
    if code == "en":
        return ReportLanguage.EN
    return ReportLanguage.OTHER


def detect_company(head_text: str) -> str | None:
    """Tente de détecter le nom de l'entreprise via les suffixes juridiques."""
    if not head_text:
        return None
    matches = _COMPANY_SUFFIX_RE.findall(head_text)
    if not matches:
        return None
    counter = Counter(m.strip() for m in matches if 4 <= len(m.strip()) <= 60)
    if not counter:
        return None
    return counter.most_common(1)[0][0]


def detect_fiscal_year(text: str) -> int | None:
    """Détecte l'année fiscale principale via plusieurs patterns."""
    found: list[int] = []
    for pattern in _FISCAL_YEAR_RES:
        for match in pattern.finditer(text):
            try:
                year = int(match.group(1))
            except (ValueError, IndexError):
                continue
            if 1990 <= year <= 2100:
                found.append(year)
    if not found:
        # Fallback : toutes les occurrences de 20XX
        all_years = [int(m) for m in re.findall(r"\b(20\d{2})\b", text)]
        if all_years:
            return Counter(all_years).most_common(1)[0][0]
        return None
    return Counter(found).most_common(1)[0][0]


def detect_currency(text: str) -> str | None:
    """Détecte la devise principale (heuristique : la plus fréquente)."""
    counts: dict[str, int] = {}
    for pattern, code in _CURRENCY_PATTERNS:
        n = len(pattern.findall(text))
        if n:
            counts[code] = counts.get(code, 0) + n
    if not counts:
        return None
    return max(counts.items(), key=lambda kv: kv[1])[0]


def detect_document_type(text: str) -> DocumentType:
    """Détermine si le rapport est plutôt financier, ESG, ou inconnu.

    Comparaison de scores : ratio normalisé du nombre d'occurrences de mots-clés.
    """
    if not text:
        return DocumentType.UNKNOWN
    lower = text.lower()
    esg_score = sum(lower.count(k) for k in _ESG_KEYWORDS)
    fin_score = sum(lower.count(k) for k in _FINANCIAL_KEYWORDS)

    if esg_score == 0 and fin_score == 0:
        return DocumentType.UNKNOWN

    # Hystérésis : on demande au moins 1.5x plus pour trancher, sinon UNKNOWN
    if esg_score >= 1.5 * max(fin_score, 1):
        return DocumentType.ESG
    if fin_score >= 1.5 * max(esg_score, 1):
        return DocumentType.FINANCIAL
    # En cas d'égalité, on privilégie ESG si son score est non négligeable
    return DocumentType.ESG if esg_score >= 5 else DocumentType.FINANCIAL


def detect_title(head_text: str) -> str | None:
    """Renvoie la première ligne non vide jugée significative comme titre."""
    for line in head_text.splitlines():
        clean = line.strip()
        if 5 <= len(clean) <= 200 and not clean.isnumeric():
            return clean
    return None


def enrich_metadata(doc: RawDocument) -> DocumentMetadata:
    """Enrichit la `DocumentMetadata` initiale du `RawDocument`.

    Renvoie une **nouvelle** instance, sans muter le document d'origine.
    """
    head_text = _extract_head_text(doc)
    full_sample = _extract_full_text_sample(doc)

    metadata = doc.metadata.model_copy(
        update={
            "company": detect_company(head_text),
            "fiscal_year": detect_fiscal_year(head_text or full_sample),
            "currency": detect_currency(full_sample),
            "language": detect_language(full_sample),
            "document_type": detect_document_type(full_sample),
            "title": detect_title(head_text),
        }
    )

    logger.info(
        "metadata.extracted",
        company=metadata.company,
        fiscal_year=metadata.fiscal_year,
        document_type=metadata.document_type,
        language=metadata.language,
        currency=metadata.currency,
    )
    return metadata
