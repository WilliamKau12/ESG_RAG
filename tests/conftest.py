"""Fixtures partagées : génération de PDFs synthétiques + embeddings mockés."""

from __future__ import annotations

import hashlib
import math
import random
from collections.abc import Callable
from pathlib import Path

import pytest
from fpdf import FPDF

from src.ingestion.schemas import Chunk
from src.retrieval.bm25 import tokenize


def _make_pdf(pages: list[str], path: Path) -> Path:
    """Crée un PDF multi-pages avec le texte fourni (une chaîne par page)."""
    pdf = FPDF(format="A4", unit="mm")
    pdf.set_margins(left=20, top=20, right=20)
    pdf.set_auto_page_break(auto=True, margin=20)
    pdf.set_font("Helvetica", size=11)
    for i, page_text in enumerate(pages):
        pdf.add_page()
        # Encodage sûr pour la fonte Helvetica core (latin-1)
        safe = page_text.encode("latin-1", "replace").decode("latin-1")
        # `write` gère correctement les retours à la ligne et le wrap
        for paragraph in safe.split("\n"):
            if paragraph.strip():
                pdf.write(6, paragraph)
            pdf.ln(6)
        if i == 0 and len(pages) == 1 and not page_text.strip():
            # cas du PDF "vide" : on n'écrit rien
            pass
    pdf.output(str(path))
    return path


@pytest.fixture
def pdf_factory(tmp_path: Path) -> Callable[..., Path]:
    """Fabrique de PDF pour les tests.

    Usage:
        path = pdf_factory(["Page 1", "Page 2"], name="rapport.pdf")
    """

    def _factory(pages: list[str], name: str = "doc.pdf") -> Path:
        out = tmp_path / name
        return _make_pdf(pages, out)

    return _factory


@pytest.fixture
def fr_esg_pdf(pdf_factory: Callable[..., Path]) -> Path:
    """Rapport ESG synthétique en français (TotalAcme S.A. 2023)."""
    page1 = (
        "Rapport de Durabilite 2023\n"
        "TotalAcme S.A.\n\n"
        "Document d'Enregistrement Universel - Volet ESG\n"
        "Exercice 2023\n\n"
        "Ce rapport presente nos engagements en matiere de developpement durable, "
        "de RSE et notre strategie climatique. Il couvre nos emissions Scope 1, "
        "Scope 2 et Scope 3 ainsi que nos engagements GRI et CDP. Toutes les "
        "donnees financieres sont exprimees en euros (EUR)."
    )
    page2 = (
        "Empreinte carbone et trajectoire climat\n\n"
        "En 2023, nos emissions Scope 1 ont diminue de 12% par rapport a 2022. "
        "Le Scope 2 (consommation d'electricite) a baisse de 8%, et le Scope 3 "
        "represente 78% de notre empreinte totale. Notre strategie de durabilite "
        "vise la neutralite carbone a horizon 2050, conformement aux standards GRI."
    )
    page3 = (
        "Diversite et inclusion\n\n"
        "Nos engagements en matiere de droits humains et de diversite progressent. "
        "Le pourcentage de femmes dans le management est passe a 42% en 2023. "
        "L'entreprise applique le cadre TCFD pour le reporting climatique."
    )
    return pdf_factory([page1, page2, page3], name="totalacme_esg_2023.fr.pdf")


@pytest.fixture
def en_financial_pdf(pdf_factory: Callable[..., Path]) -> Path:
    """Synthetic financial report in English (Acme Corp 2022 Annual Report)."""
    page1 = (
        "Acme Corporation\n"
        "Annual Report - Fiscal Year 2022\n\n"
        "Form 10-K filing\n\n"
        "This consolidated financial statements presents our revenue, EBITDA, "
        "and operating income for the year ended December 31, 2022. All figures "
        "are presented in US dollars (USD)."
    )
    page2 = (
        "Management Discussion and Analysis\n\n"
        "Total revenue grew by 15% year over year, reaching USD 4.2 billion. "
        "Operating income (EBIT) increased to USD 720 million, with EBITDA "
        "margin expanding to 28%. Earnings per share rose to USD 3.45."
    )
    return pdf_factory([page1, page2], name="acme_annual_2022.en.pdf")


@pytest.fixture
def empty_pdf(pdf_factory: Callable[..., Path]) -> Path:
    """PDF avec une page quasi vide (pour tester EmptyDocumentError)."""
    return pdf_factory([" "], name="empty.pdf")


# ============================== Embeddings mockés ==============================


class FakeEmbeddings:
    """Embeddings déterministes basés sur le bag-of-words (rapide, pas de modèle).

    Implémente l'interface EmbeddingsProtocol attendue par le retriever.
    Les vecteurs sont L2-normalisés.
    """

    DIM = 64

    def __init__(self, dim: int | None = None) -> None:
        self.dim = dim or self.DIM

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        for tok in tokenize(text) or [text]:
            h = int(hashlib.md5(tok.encode("utf-8"), usedforsecurity=False).hexdigest(), 16)
            idx = h % self.dim
            sign = 1.0 if (h >> 8) % 2 == 0 else -1.0
            v[idx] += sign
        norm = math.sqrt(sum(x * x for x in v))
        if norm == 0:
            return v
        return [x / norm for x in v]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


@pytest.fixture
def fake_embeddings() -> FakeEmbeddings:
    return FakeEmbeddings()


# ============================== Corpus de chunks ==============================


def _make_chunk(
    chunk_id: str,
    document_id: str,
    text: str,
    *,
    chunk_index: int = 0,
    page: int = 1,
    company: str | None = "Acme",
    fiscal_year: int | None = 2023,
    document_type: str = "esg",
    language: str = "fr",
) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        document_id=document_id,
        text=text,
        page_start=page,
        page_end=page,
        chunk_index=chunk_index,
        is_table=False,
        metadata={
            "company": company,
            "fiscal_year": fiscal_year,
            "document_type": document_type,
            "language": language,
            "currency": "EUR",
            "source_path": f"/data/raw/{document_id}.pdf",
            "title": f"Rapport {company}",
            "sector": None,
        },
    )


@pytest.fixture
def sample_chunks() -> list[Chunk]:
    """Petit corpus de 6 chunks couvrant 2 entreprises et plusieurs sujets."""
    random.seed(0)
    return [
        _make_chunk(
            "doc1-c00000",
            "doc1",
            "TotalAcme a réduit ses émissions Scope 1 de 12% en 2023.",
            chunk_index=0,
            company="TotalAcme",
        ),
        _make_chunk(
            "doc1-c00001",
            "doc1",
            "Le Scope 3 représente 78% de l'empreinte carbone du Groupe TotalAcme.",
            chunk_index=1,
            company="TotalAcme",
        ),
        _make_chunk(
            "doc1-c00002",
            "doc1",
            "Le pourcentage de femmes au management de TotalAcme est de 42% en 2023.",
            chunk_index=2,
            company="TotalAcme",
        ),
        _make_chunk(
            "doc2-c00000",
            "doc2",
            "Acme Corp posted USD 4.2 billion in revenue for fiscal year 2022.",
            chunk_index=0,
            company="Acme Corp",
            fiscal_year=2022,
            document_type="financial",
            language="en",
        ),
        _make_chunk(
            "doc2-c00001",
            "doc2",
            "Acme Corp EBITDA margin expanded to 28% with operating income of USD 720 million.",
            chunk_index=1,
            company="Acme Corp",
            fiscal_year=2022,
            document_type="financial",
            language="en",
        ),
        _make_chunk(
            "doc2-c00002",
            "doc2",
            "The earnings per share of Acme Corp rose to USD 3.45 in 2022.",
            chunk_index=2,
            company="Acme Corp",
            fiscal_year=2022,
            document_type="financial",
            language="en",
        ),
    ]
