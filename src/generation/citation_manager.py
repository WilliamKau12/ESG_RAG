"""Gestion des citations [N] dans la réponse du LLM.

Pipeline :
1. Le LLM est invité à utiliser des marqueurs ``[1]``, ``[2]`` correspondant aux
   extraits fournis.
2. Après génération, on **extrait** ces marqueurs, on **valide** qu'ils pointent
   à un extrait fourni, et on construit des objets ``Citation``.
3. On produit aussi une version "humaine" de la réponse avec
   ``[Source: doc.pdf, p.42]`` à la place des numéros.
"""

from __future__ import annotations

import re
from collections import OrderedDict

from src.generation.schemas import Citation
from src.retrieval.schemas import RetrievedChunk

# Capture [1], [12], etc. (autorise les listes simples [1,2,3] et [1, 2])
_CITATION_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


def extract_citation_ids(text: str) -> list[int]:
    """Retourne la liste ordonnée des IDs de citations utilisés dans le texte.

    Les citations multiples ``[1,2]`` sont étendues à ``[1, 2]``. Préserve
    l'ordre d'apparition mais dédoublonne.
    """
    seen: OrderedDict[int, None] = OrderedDict()
    for match in _CITATION_RE.finditer(text):
        for raw in match.group(1).split(","):
            try:
                cid = int(raw.strip())
            except ValueError:
                continue
            seen.setdefault(cid, None)
    return list(seen.keys())


def _build_citation(citation_id: int, chunk: RetrievedChunk, snippet_max: int = 220) -> Citation:
    text = chunk.chunk.text.replace("\n", " ").strip()
    if len(text) > snippet_max:
        text = text[:snippet_max].rsplit(" ", 1)[0] + "…"
    meta = chunk.chunk.metadata
    return Citation(
        citation_id=citation_id,
        chunk_id=chunk.chunk.chunk_id,
        document_id=chunk.chunk.document_id,
        source_path=str(meta.get("source_path") or ""),
        page_start=chunk.chunk.page_start,
        page_end=chunk.chunk.page_end,
        company=meta.get("company"),
        fiscal_year=meta.get("fiscal_year"),
        snippet=text,
    )


def map_citations(
    answer_text: str,
    numbered_chunks: list[RetrievedChunk],
) -> tuple[list[Citation], list[int]]:
    """Mappe les marqueurs ``[N]`` de la réponse vers des objets Citation.

    Args:
        answer_text: réponse brute du LLM.
        numbered_chunks: chunks dans l'ordre où ils ont été numérotés
            ([0] -> [1], [1] -> [2], …).

    Returns:
        (citations, invalid_ids) où invalid_ids contient les marqueurs cités
        mais ne correspondant à aucun extrait fourni.
    """
    ids_used = extract_citation_ids(answer_text)
    citations: list[Citation] = []
    invalid: list[int] = []
    for cid in ids_used:
        idx = cid - 1
        if 0 <= idx < len(numbered_chunks):
            citations.append(_build_citation(cid, numbered_chunks[idx]))
        else:
            invalid.append(cid)
    return citations, invalid


def replace_inline_markers(answer_text: str, citations: list[Citation]) -> str:
    """Remplace ``[N]`` par ``[Source: doc.pdf, p.42]`` dans la réponse."""
    if not citations:
        return answer_text
    mapping = {c.citation_id: c.short_label for c in citations}

    def _sub(match: re.Match[str]) -> str:
        parts = [p.strip() for p in match.group(1).split(",")]
        labels = []
        for part in parts:
            try:
                cid = int(part)
            except ValueError:
                continue
            if cid in mapping:
                labels.append(mapping[cid])
            else:
                labels.append(f"[?{cid}]")
        return " ".join(labels) if labels else match.group(0)

    return _CITATION_RE.sub(_sub, answer_text)


def has_unsourced_numbers(answer_text: str) -> bool:
    """Heuristique : détecte une donnée chiffrée non suivie d'une citation.

    Un nombre est considéré comme "non sourcé" s'il apparaît dans un fragment
    de phrase sans marqueur [N] dans la même phrase.
    """
    # Un nombre suivi par "%" ou unité, ou seul (>= 2 chiffres)
    number_re = re.compile(r"\b\d[\d ,. ]*\b(?:\s*%|\s*M€|\s*Mds?€|\s*USD|\s*EUR|\s*tCO2(?:eq)?)?")
    sentences = re.split(r"(?<=[.!?])\s+", answer_text)
    for sent in sentences:
        has_number = bool(number_re.search(sent))
        if not has_number:
            continue
        # On exige une citation dans la même phrase
        if not _CITATION_RE.search(sent):
            return True
    return False
