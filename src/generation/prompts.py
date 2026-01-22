"""Templates de prompts pour la génération en français.

Architecture choisie :
- Le LLM cite les sources via des marqueurs ``[N]`` correspondant aux extraits
  numérotés dans le contexte. Le ``citation_manager`` les remplace ensuite par
  un format humain ``[Source: rapport.pdf, p.42]``.
- Refus explicite via la chaîne ``INFO_INTROUVABLE`` quand l'information n'est
  pas dans les extraits — capté par le pipeline qui produit alors un message
  utilisateur propre.
"""

from __future__ import annotations

from src.generation.schemas import AnswerDomain
from src.retrieval.schemas import RetrievedChunk

REFUSAL_TOKEN = "INFO_INTROUVABLE"

REFUSAL_MESSAGE_FR = (
    "Je ne dispose pas d'informations suffisantes dans les documents fournis "
    "pour répondre de manière fiable à cette question."
)

# ---------------------- system prompts ----------------------

_SYSTEM_BASE_FR = """Tu es un assistant expert en analyse de rapports financiers et de durabilité (ESG).

RÈGLES STRICTES — à respecter sans exception :
1. Réponds UNIQUEMENT à partir des extraits numérotés ci-dessous. N'utilise AUCUNE connaissance externe.
2. Si l'information n'est pas présente, réponds EXACTEMENT : INFO_INTROUVABLE (rien d'autre, pas d'explication).
3. Cite TOUJOURS tes sources via les marqueurs [1], [2], etc. correspondant aux extraits utilisés.
4. Toute donnée chiffrée (montant, pourcentage, date, scope) DOIT être suivie immédiatement d'un marqueur [N].
5. Reste concis (3 à 6 phrases maximum) et factuel. N'invente JAMAIS de chiffre.
6. Réponds en FRANÇAIS, même si les extraits sont en anglais."""

_DOMAIN_PREAMBLE = {
    AnswerDomain.FINANCIAL: (
        "Domaine : analyse financière (10-K, URD, rapports annuels, comptes consolidés). "
        "Sois précis sur les KPIs : chiffre d'affaires, EBITDA, EBIT, résultat net, EPS, "
        "marges, cash-flow, dette nette. Conserve les unités (M€, $, %)."
    ),
    AnswerDomain.ESG: (
        "Domaine : analyse extra-financière / ESG (CSR, durabilité, DPEF, GRI, CDP, TCFD). "
        "Sois précis sur les indicateurs : Scope 1/2/3 (en tCO2eq), intensité carbone, "
        "consommation d'énergie, diversité, accidents (TRIR), gouvernance."
    ),
    AnswerDomain.GENERAL: (
        "Domaine : analyse générale de rapports d'entreprise."
    ),
}

USER_TEMPLATE_FR = """{system}

{domain}

EXTRAITS NUMÉROTÉS :
{context}

QUESTION DE L'UTILISATEUR :
{question}

RÉPONSE (en français, concise, avec marqueurs [N]) :"""


def format_chunk_for_prompt(idx: int, chunk: RetrievedChunk, max_chars: int = 1500) -> str:
    """Formate un chunk en bloc préfixé `[N] (page X, doc: ...)`."""
    text = chunk.chunk.text
    if len(text) > max_chars:
        text = text[:max_chars].rsplit(" ", 1)[0] + " […]"
    meta = chunk.chunk.metadata
    page_label = (
        f"p.{chunk.chunk.page_start}"
        if chunk.chunk.page_start == chunk.chunk.page_end
        else f"p.{chunk.chunk.page_start}-{chunk.chunk.page_end}"
    )
    from pathlib import Path

    src = Path(meta.get("source_path") or chunk.chunk.document_id).name
    company = meta.get("company") or ""
    year = meta.get("fiscal_year")
    header_extra = []
    if company:
        header_extra.append(str(company))
    if year:
        header_extra.append(str(year))
    header = f"[{idx}] ({page_label}, doc: {src}"
    if header_extra:
        header += f", {', '.join(header_extra)}"
    header += ")"
    return f"{header}\n{text}".strip()


def build_context_block(chunks: list[RetrievedChunk], max_chunks: int = 5) -> str:
    """Numérote et formate les extraits utilisés."""
    selected = chunks[:max_chunks]
    blocks = [format_chunk_for_prompt(i + 1, c) for i, c in enumerate(selected)]
    return "\n\n".join(blocks)


def build_prompt(
    question: str,
    chunks: list[RetrievedChunk],
    domain: AnswerDomain = AnswerDomain.GENERAL,
    max_chunks: int = 5,
) -> str:
    """Construit le prompt final passé au LLM."""
    context = build_context_block(chunks, max_chunks=max_chunks) or "(aucun extrait fourni)"
    return USER_TEMPLATE_FR.format(
        system=_SYSTEM_BASE_FR,
        domain=_DOMAIN_PREAMBLE.get(domain, _DOMAIN_PREAMBLE[AnswerDomain.GENERAL]),
        context=context,
        question=question.strip(),
    )


def domain_for_chunks(chunks: list[RetrievedChunk]) -> AnswerDomain:
    """Heuristique : si la majorité des chunks sont ESG ou financier, on spécialise."""
    if not chunks:
        return AnswerDomain.GENERAL
    counts = {"esg": 0, "financial": 0, "other": 0}
    for c in chunks:
        dt = c.chunk.metadata.get("document_type")
        if dt == "esg":
            counts["esg"] += 1
        elif dt == "financial":
            counts["financial"] += 1
        else:
            counts["other"] += 1
    top = max(counts, key=lambda k: counts[k])
    if top == "esg" and counts["esg"] >= max(1, len(chunks) // 2):
        return AnswerDomain.ESG
    if top == "financial" and counts["financial"] >= max(1, len(chunks) // 2):
        return AnswerDomain.FINANCIAL
    return AnswerDomain.GENERAL
