"""Tests d'ingestion : preprocessing, PDF loader, metadata, chunking, pipeline."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pytest

from src.ingestion import (
    Chunk,
    DocumentChunker,
    DocumentType,
    EmptyDocumentError,
    PDFLoader,
    PDFLoadError,
    RawDocument,
    ReportLanguage,
    compute_file_hash,
    enrich_metadata,
    ingest_directory,
    ingest_file,
    persist_chunks,
)
from src.ingestion.preprocessing import (
    clean_table,
    clean_text,
    normalize_number,
    remove_repeated_headers_footers,
    table_to_markdown,
)

# ============================== preprocessing ==============================

class TestPreprocessing:

    def test_clean_text_hyphen_wrap(self) -> None:
        assert clean_text("infor-\nmation") == "information"

    def test_clean_text_soft_newlines(self) -> None:
        assert clean_text("ligne1\nligne2") == "ligne1 ligne2"

    def test_clean_text_preserves_paragraphs(self) -> None:
        assert clean_text("para1\n\npara2") == "para1\n\npara2"

    def test_clean_text_removes_isolated_page_numbers(self) -> None:
        out = clean_text("Texte\n\n12\n\nSuite du texte")
        assert "12" not in out.split()

    def test_clean_text_empty(self) -> None:
        assert clean_text("") == ""

    def test_normalize_number_french_format(self) -> None:
        assert normalize_number("1 234,56") == "1234.56"

    def test_normalize_number_us_format_unchanged(self) -> None:
        assert normalize_number("1234.56") == "1234.56"

    def test_normalize_number_keeps_currency(self) -> None:
        assert "€" in normalize_number("1 234,56 €")

    def test_clean_table_drops_empty_rows(self) -> None:
        table = [["A", "B"], ["", ""], ["1", "2"]]
        cleaned = clean_table(table)
        assert cleaned == [["A", "B"], ["1", "2"]]

    def test_clean_table_handles_none(self) -> None:
        cleaned = clean_table([["A", None], [None, "x"]])
        assert cleaned == [["A", ""], ["", "x"]]

    def test_table_to_markdown(self) -> None:
        md = table_to_markdown([["Annee", "CA"], ["2022", "100"], ["2023", "120"]])
        assert "| Annee | CA |" in md
        assert "| --- | --- |" in md
        assert "| 2022 | 100 |" in md

    def test_remove_repeated_headers(self) -> None:
        pages = [
            "TotalAcme - Rapport 2023\nContenu unique 1",
            "TotalAcme - Rapport 2023\nContenu unique 2",
            "TotalAcme - Rapport 2023\nContenu unique 3",
            "TotalAcme - Rapport 2023\nContenu unique 4",
        ]
        cleaned = remove_repeated_headers_footers(pages)
        for page in cleaned:
            assert "TotalAcme - Rapport 2023" not in page


# ============================== PDF loader ==============================

class TestPDFLoader:

    def test_load_returns_raw_document(self, fr_esg_pdf: Path) -> None:
        doc = PDFLoader().load(fr_esg_pdf)
        assert isinstance(doc, RawDocument)
        assert doc.metadata.n_pages == 3
        assert len(doc.pages) == 3

    def test_load_extracts_text(self, fr_esg_pdf: Path) -> None:
        doc = PDFLoader().load(fr_esg_pdf)
        full = doc.full_text
        assert "TotalAcme" in full
        assert "Scope 1" in full

    def test_load_computes_hash(self, fr_esg_pdf: Path) -> None:
        h1 = compute_file_hash(fr_esg_pdf)
        doc = PDFLoader().load(fr_esg_pdf)
        assert doc.metadata.file_hash == h1
        assert len(h1) == 64  # SHA-256 hex

    def test_load_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(PDFLoadError):
            PDFLoader().load(tmp_path / "missing.pdf")

    def test_load_wrong_extension_raises(self, tmp_path: Path) -> None:
        bogus = tmp_path / "doc.txt"
        bogus.write_text("hello")
        with pytest.raises(PDFLoadError):
            PDFLoader().load(bogus)

    def test_empty_pdf_raises(self, empty_pdf: Path) -> None:
        with pytest.raises(EmptyDocumentError):
            PDFLoader().load(empty_pdf)


# ============================== metadata extractor ==============================

class TestMetadataExtractor:

    def test_detects_french_esg_report(self, fr_esg_pdf: Path) -> None:
        doc = PDFLoader().load(fr_esg_pdf)
        meta = enrich_metadata(doc)
        assert meta.language == ReportLanguage.FR.value
        assert meta.document_type == DocumentType.ESG.value
        assert meta.fiscal_year == 2023
        assert meta.currency == "EUR"
        assert meta.company is not None and "TotalAcme" in meta.company

    def test_detects_english_financial_report(self, en_financial_pdf: Path) -> None:
        doc = PDFLoader().load(en_financial_pdf)
        meta = enrich_metadata(doc)
        assert meta.language == ReportLanguage.EN.value
        assert meta.document_type == DocumentType.FINANCIAL.value
        assert meta.fiscal_year == 2022
        assert meta.currency == "USD"
        assert meta.company is not None and "Acme" in meta.company

    def test_metadata_immutable_returns_new_instance(self, fr_esg_pdf: Path) -> None:
        doc = PDFLoader().load(fr_esg_pdf)
        original = doc.metadata
        new_meta = enrich_metadata(doc)
        assert original.company is None
        assert new_meta.company is not None


# ============================== chunking ==============================

class TestChunking:

    def test_chunker_produces_chunks(self, fr_esg_pdf: Path) -> None:
        doc = PDFLoader().load(fr_esg_pdf)
        doc = RawDocument(metadata=enrich_metadata(doc), pages=doc.pages)
        chunks = DocumentChunker(chunk_size=300, chunk_overlap=50).chunk(doc)
        assert len(chunks) > 0
        assert all(isinstance(c, Chunk) for c in chunks)

    def test_chunks_have_consistent_doc_id(self, fr_esg_pdf: Path) -> None:
        doc = PDFLoader().load(fr_esg_pdf)
        doc = RawDocument(metadata=enrich_metadata(doc), pages=doc.pages)
        chunks = DocumentChunker().chunk(doc)
        ids = {c.document_id for c in chunks}
        assert len(ids) == 1
        assert ids.pop() == doc.metadata.file_hash

    def test_chunks_carry_metadata(self, fr_esg_pdf: Path) -> None:
        doc = PDFLoader().load(fr_esg_pdf)
        doc = RawDocument(metadata=enrich_metadata(doc), pages=doc.pages)
        chunks = DocumentChunker().chunk(doc)
        sample = chunks[0]
        assert "company" in sample.metadata
        assert sample.page_start >= 1
        assert sample.page_end >= sample.page_start

    def test_chunks_have_unique_ids(self, fr_esg_pdf: Path) -> None:
        doc = PDFLoader().load(fr_esg_pdf)
        doc = RawDocument(metadata=enrich_metadata(doc), pages=doc.pages)
        chunks = DocumentChunker().chunk(doc)
        ids = [c.chunk_id for c in chunks]
        assert len(ids) == len(set(ids))

    def test_chunker_invalid_overlap(self) -> None:
        with pytest.raises(Exception):
            DocumentChunker(chunk_size=100, chunk_overlap=200)

    def test_chunk_to_langchain_metadata_is_flat(self, fr_esg_pdf: Path) -> None:
        doc = PDFLoader().load(fr_esg_pdf)
        doc = RawDocument(metadata=enrich_metadata(doc), pages=doc.pages)
        chunks = DocumentChunker().chunk(doc)
        flat = chunks[0].to_langchain_metadata()
        for v in flat.values():
            assert v is None or isinstance(v, (str, int, float, bool))


# ============================== pipeline ==============================

class TestPipeline:

    def test_ingest_file_returns_chunks(self, fr_esg_pdf: Path) -> None:
        doc, chunks = ingest_file(fr_esg_pdf)
        assert doc.metadata.fiscal_year == 2023
        assert len(chunks) > 0

    def test_persist_chunks_writes_jsonl(
        self, fr_esg_pdf: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from src.config.settings import settings as global_settings

        monkeypatch.setattr(global_settings, "processed_dir", tmp_path)
        _, chunks = ingest_file(fr_esg_pdf)
        out = persist_chunks(chunks, document_id=chunks[0].document_id)
        assert out.exists()
        with out.open() as f:
            lines = [json.loads(line) for line in f]
        assert len(lines) == len(chunks)
        assert "chunk_id" in lines[0]

    def test_ingest_directory(
        self,
        pdf_factory: Callable[..., Path],
        fr_esg_pdf: Path,
        en_financial_pdf: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Simule un dossier raw avec deux PDFs et un dossier processed propre
        raw = tmp_path / "raw"
        raw.mkdir()
        for src in (fr_esg_pdf, en_financial_pdf):
            (raw / src.name).write_bytes(src.read_bytes())

        from src.config.settings import settings as global_settings

        monkeypatch.setattr(global_settings, "processed_dir", tmp_path / "proc")

        results = ingest_directory(raw)
        assert len(results) == 2
        assert all(n > 0 for n in results.values())
