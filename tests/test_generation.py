"""Tests du module generation : prompts, citations, LLM chain."""

from __future__ import annotations

from collections.abc import Iterator

from src.generation import (
    REFUSAL_MESSAGE_FR,
    REFUSAL_TOKEN,
    AnswerDomain,
    AnswerGenerator,
    Citation,
    GenerationContext,
    build_context_block,
    build_prompt,
    domain_for_chunks,
    extract_citation_ids,
    has_unsourced_numbers,
    map_citations,
    replace_inline_markers,
)
from src.ingestion.schemas import Chunk
from src.retrieval.schemas import RetrievalMethod, RetrievedChunk


def _wrap(chunks: list[Chunk]) -> list[RetrievedChunk]:
    return [
        RetrievedChunk(chunk=c, score=0.9 - 0.1 * i, rank=i, method=RetrievalMethod.HYBRID)
        for i, c in enumerate(chunks)
    ]


# ============================== prompts ==============================


class TestPrompts:

    def test_build_context_block_numbers_chunks(self, sample_chunks: list[Chunk]) -> None:
        block = build_context_block(_wrap(sample_chunks[:3]), max_chunks=3)
        assert "[1]" in block and "[2]" in block and "[3]" in block

    def test_build_context_block_truncates(self, sample_chunks: list[Chunk]) -> None:
        block = build_context_block(_wrap(sample_chunks), max_chunks=2)
        assert "[1]" in block and "[2]" in block
        assert "[3]" not in block

    def test_build_prompt_contains_question_and_rules(
        self, sample_chunks: list[Chunk]
    ) -> None:
        prompt = build_prompt(
            "Quelles sont les émissions Scope 1 ?",
            _wrap(sample_chunks[:2]),
            domain=AnswerDomain.ESG,
        )
        assert "Quelles sont les émissions Scope 1 ?" in prompt
        assert REFUSAL_TOKEN in prompt
        assert "[1]" in prompt
        assert "ESG" in prompt or "extra-financière" in prompt
        assert "FRANÇAIS" in prompt

    def test_domain_detection_esg(self, sample_chunks: list[Chunk]) -> None:
        # Les 3 premiers chunks sont 'esg'
        assert domain_for_chunks(_wrap(sample_chunks[:3])) == AnswerDomain.ESG

    def test_domain_detection_financial(self, sample_chunks: list[Chunk]) -> None:
        # Les 3 derniers chunks sont 'financial'
        assert domain_for_chunks(_wrap(sample_chunks[3:])) == AnswerDomain.FINANCIAL

    def test_domain_empty(self) -> None:
        assert domain_for_chunks([]) == AnswerDomain.GENERAL


# ============================== citations ==============================


class TestCitationManager:

    def test_extract_simple(self) -> None:
        text = "Le Scope 1 a baissé de 12% [1] et le Scope 3 représente 78% [2]."
        assert extract_citation_ids(text) == [1, 2]

    def test_extract_compound(self) -> None:
        text = "Les KPIs progressent [1, 2, 3] sur trois axes."
        assert extract_citation_ids(text) == [1, 2, 3]

    def test_extract_dedup_preserve_order(self) -> None:
        text = "[3] puis [1] et encore [3]."
        assert extract_citation_ids(text) == [3, 1]

    def test_map_citations_valid(self, sample_chunks: list[Chunk]) -> None:
        text = "Réponse [1] et [3]."
        cits, invalid = map_citations(text, _wrap(sample_chunks[:3]))
        assert {c.citation_id for c in cits} == {1, 3}
        assert invalid == []
        assert all(isinstance(c, Citation) for c in cits)
        assert cits[0].chunk_id == sample_chunks[0].chunk_id

    def test_map_citations_invalid(self, sample_chunks: list[Chunk]) -> None:
        text = "Réponse [1] et [99]."
        cits, invalid = map_citations(text, _wrap(sample_chunks[:2]))
        assert {c.citation_id for c in cits} == {1}
        assert invalid == [99]

    def test_replace_inline_markers(self, sample_chunks: list[Chunk]) -> None:
        text = "Le Scope 1 a baissé [1] et le Scope 3 représente 78% [2]."
        cits, _ = map_citations(text, _wrap(sample_chunks[:2]))
        rewritten = replace_inline_markers(text, cits)
        assert "[1]" not in rewritten
        assert "[Source:" in rewritten

    def test_replace_compound_markers(self, sample_chunks: list[Chunk]) -> None:
        text = "Plusieurs sources [1, 2] confirment ce point."
        cits, _ = map_citations(text, _wrap(sample_chunks[:2]))
        rewritten = replace_inline_markers(text, cits)
        assert rewritten.count("[Source:") == 2

    def test_has_unsourced_numbers_true(self) -> None:
        assert has_unsourced_numbers("Le revenu a atteint 4.2 milliards en 2022.") is True

    def test_has_unsourced_numbers_false(self) -> None:
        assert has_unsourced_numbers("Le revenu a atteint 4.2 milliards en 2022 [1].") is False

    def test_short_label_single_page(self, sample_chunks: list[Chunk]) -> None:
        c = Citation(
            citation_id=1,
            chunk_id="x",
            document_id="d",
            source_path="/data/raw/rapport.pdf",
            page_start=42,
            page_end=42,
            snippet="x",
        )
        assert c.short_label == "[Source: rapport.pdf, p.42]"

    def test_short_label_range(self) -> None:
        c = Citation(
            citation_id=2,
            chunk_id="x",
            document_id="d",
            source_path="/data/raw/rapport.pdf",
            page_start=10,
            page_end=12,
            snippet="x",
        )
        assert c.short_label == "[Source: rapport.pdf, p.10-12]"


# ============================== AnswerGenerator (LLM mock) ==============================


class FakeLLM:
    """LLM stub : retourne ce qui lui est passé à l'init."""

    def __init__(self, response: str) -> None:
        self.response = response
        self.last_prompt: str | None = None

    def invoke(self, prompt: str) -> str:
        self.last_prompt = prompt
        return self.response

    def stream(self, prompt: str) -> Iterator[str]:
        yield self.response


class TestAnswerGenerator:

    def test_generate_with_valid_citations(self, sample_chunks: list[Chunk]) -> None:
        llm = FakeLLM(
            "Le Scope 1 de TotalAcme a baissé de 12% en 2023 [1]. "
            "Le Scope 3 représente 78% des émissions [2]."
        )
        gen = AnswerGenerator(llm=llm)
        ans = gen.generate(
            GenerationContext(
                question="Quelles sont les émissions de TotalAcme en 2023 ?",
                chunks=_wrap(sample_chunks[:3]),
            )
        )
        assert not ans.no_answer
        assert len(ans.citations) == 2
        assert ans.citations[0].citation_id == 1
        assert "[Source:" in ans.answer_with_sources
        assert ans.confidence > 0.5
        assert ans.domain == AnswerDomain.ESG

    def test_generate_refusal(self, sample_chunks: list[Chunk]) -> None:
        llm = FakeLLM(REFUSAL_TOKEN)
        gen = AnswerGenerator(llm=llm)
        ans = gen.generate(
            GenerationContext(
                question="Question sans rapport avec les extraits ?",
                chunks=_wrap(sample_chunks[:2]),
            )
        )
        assert ans.no_answer
        assert ans.refusal_reason
        assert ans.answer == REFUSAL_MESSAGE_FR

    def test_generate_no_chunks(self) -> None:
        llm = FakeLLM("ne devrait pas être appelé")
        gen = AnswerGenerator(llm=llm)
        ans = gen.generate(
            GenerationContext(question="Question", chunks=[])
        )
        assert ans.no_answer
        assert llm.last_prompt is None  # le LLM n'a pas été invoqué

    def test_generate_invalid_citation_id_lowers_confidence(
        self, sample_chunks: list[Chunk]
    ) -> None:
        llm = FakeLLM("Réponse [1] et [42] avec une citation invalide.")
        ans = AnswerGenerator(llm=llm).generate(
            GenerationContext(
                question="Q?",
                chunks=_wrap(sample_chunks[:2]),
            )
        )
        assert 42 in ans.metadata["invalid_citation_ids"]
        assert ans.confidence < 1.0

    def test_generate_unsourced_number_lowers_confidence(
        self, sample_chunks: list[Chunk]
    ) -> None:
        llm = FakeLLM("Le Scope 1 a baissé de 12% en 2023.")  # aucune citation
        ans = AnswerGenerator(llm=llm).generate(
            GenerationContext(question="Q?", chunks=_wrap(sample_chunks[:2]))
        )
        assert ans.confidence < 0.6
        assert ans.metadata["warnings"]

    def test_generate_used_chunk_ids(self, sample_chunks: list[Chunk]) -> None:
        llm = FakeLLM("Réponse [1] [2] [1].")
        ans = AnswerGenerator(llm=llm).generate(
            GenerationContext(question="Q?", chunks=_wrap(sample_chunks[:3]))
        )
        # ids dédupliqués
        assert len(ans.used_chunk_ids) == 2
