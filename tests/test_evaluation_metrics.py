"""Tests des métriques + dataset + benchmark."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.evaluation import (
    AggregateMetrics,
    BenchmarkRunner,
    EvalDataset,
    EvalExample,
    ExampleResult,
    aggregate,
    citation_validity,
    context_recall,
    decision_accuracy,
    export_report,
    get_sample_totalacme_dataset,
    keyword_recall,
    number_recall,
    retrieval_hit,
)
from src.evaluation.ragas_eval import ragas_available
from src.generation.schemas import Citation, GeneratedAnswer
from src.ingestion.schemas import Chunk
from src.retrieval.schemas import RetrievalMethod, RetrievedChunk

# ============================== Helpers ==============================


def _ans(text: str, citations: list[Citation] | None = None, no_answer: bool = False) -> GeneratedAnswer:
    return GeneratedAnswer(
        question="?",
        answer=text,
        answer_with_sources=text,
        citations=citations or [],
        no_answer=no_answer,
        confidence=0.8,
    )


def _wrap(chunks: list[Chunk]) -> list[RetrievedChunk]:
    return [
        RetrievedChunk(chunk=c, score=0.9 - 0.1 * i, rank=i, method=RetrievalMethod.HYBRID)
        for i, c in enumerate(chunks)
    ]


# ============================== Dataset ==============================


class TestDataset:

    def test_sample_dataset(self) -> None:
        d = get_sample_totalacme_dataset()
        assert len(d) == 5
        assert all(ex.question for ex in d.examples)

    def test_roundtrip_json(self, tmp_path: Path) -> None:
        d = get_sample_totalacme_dataset()
        out = tmp_path / "ds.json"
        d.to_json(out)
        d2 = EvalDataset.from_json(out)
        assert d2.name == d.name
        assert len(d2) == len(d)


# ============================== Métriques unitaires ==============================


class TestMetricsUnits:

    def test_number_recall_full(self) -> None:
        assert number_recall("Scope 1 a baissé de 12% en 2023.", ["12", "2023"]) == 1.0

    def test_number_recall_partial(self) -> None:
        assert number_recall("Scope 1 a baissé de 12%.", ["12", "2023"]) == 0.5

    def test_number_recall_french_format(self) -> None:
        assert number_recall("Le revenu est 1 234,56 €.", ["1234.56"]) == 1.0

    def test_number_recall_empty(self) -> None:
        assert number_recall("anything", []) == 1.0

    def test_keyword_recall(self) -> None:
        assert keyword_recall("Le Scope 1 est élevé.", ["Scope 1"]) == 1.0
        assert keyword_recall("Le scope 1 est élevé.", ["Scope 1"]) == 1.0
        assert keyword_recall("Texte sans rapport.", ["Scope 1"]) == 0.0

    def test_citation_validity(self) -> None:
        ans = _ans(
            "Texte [1] [2].",
            citations=[
                Citation(
                    citation_id=1,
                    chunk_id="a",
                    document_id="d",
                    source_path="x.pdf",
                    page_start=1,
                    page_end=1,
                    snippet="x",
                ),
            ],
        )
        ans.metadata = {"invalid_citation_ids": [99]}
        assert citation_validity(ans) == pytest.approx(0.5)

    def test_context_recall(self, sample_chunks: list[Chunk]) -> None:
        wrapped = _wrap(sample_chunks[:2])
        assert context_recall(wrapped, ["Scope 1", "TotalAcme"]) == 1.0
        assert context_recall(wrapped, ["inexistant"]) == 0.0

    def test_retrieval_hit(self, sample_chunks: list[Chunk]) -> None:
        wrapped = _wrap(sample_chunks[:2])
        assert retrieval_hit(wrapped, ["Scope 1", "inexistant"]) == 1.0
        assert retrieval_hit(wrapped, ["inexistant"]) == 0.0

    def test_decision_accuracy(self) -> None:
        assert decision_accuracy(_ans("ok"), expected_must_answer=True) == 1.0
        assert decision_accuracy(_ans("", no_answer=True), expected_must_answer=False) == 1.0
        assert decision_accuracy(_ans("ok"), expected_must_answer=False) == 0.0


# ============================== Aggrégation ==============================


class TestAggregate:

    def test_aggregate_empty(self) -> None:
        agg = aggregate([])
        assert agg.n_examples == 0

    def test_aggregate_combines(self) -> None:
        results = [
            ExampleResult(
                question="q1",
                number_recall=1.0,
                keyword_recall=1.0,
                citation_validity=1.0,
                context_recall=1.0,
                retrieval_hit=1.0,
                decision_accuracy=1.0,
                confidence=0.9,
                hallucination_score=0.1,
                decision="accept",
            ),
            ExampleResult(
                question="q2",
                number_recall=0.0,
                keyword_recall=0.5,
                citation_validity=0.0,
                context_recall=0.0,
                retrieval_hit=0.0,
                decision_accuracy=0.0,
                confidence=0.3,
                hallucination_score=0.7,
                decision="reject",
            ),
        ]
        agg = aggregate(results)
        assert agg.n_examples == 2
        assert agg.number_recall == pytest.approx(0.5)
        assert agg.avg_confidence == pytest.approx(0.6)
        assert agg.decision_counts == {"accept": 1, "reject": 1}


# ============================== Benchmark intégré ==============================


class FakeLLMScripted:
    """Renvoie une réponse différente selon la question.

    On extrait le bloc question du prompt (après ``QUESTION DE L'UTILISATEUR :``)
    pour éviter les faux positifs avec des mots-clés présents dans les chunks.
    """

    def __init__(self, mapping: dict[str, str], default: str = "INFO_INTROUVABLE") -> None:
        self.mapping = mapping
        self.default = default

    def _extract_question(self, prompt: str) -> str:
        marker = "QUESTION DE L'UTILISATEUR :"
        idx = prompt.find(marker)
        if idx < 0:
            return prompt
        after = prompt[idx + len(marker) :]
        end = after.find("RÉPONSE")
        return (after[:end] if end >= 0 else after).strip()

    def invoke(self, prompt: str) -> str:
        question = self._extract_question(prompt)
        for q_key, ans in self.mapping.items():
            if q_key in question:
                return ans
        return self.default

    def stream(self, prompt: str):  # type: ignore[no-untyped-def]
        yield self.invoke(prompt)


class FakeNLI:
    def score_pairs(self, pairs):  # type: ignore[no-untyped-def]
        return [{"entailment": 0.9, "neutral": 0.05, "contradiction": 0.05} for _ in pairs]


@pytest.fixture
def bench_components(sample_chunks: list[Chunk], fake_embeddings):  # type: ignore[no-untyped-def]
    from src.retrieval.bm25 import BM25Index
    from src.retrieval.vector_store import ChromaVectorStore

    vs = ChromaVectorStore(collection_name="bench_test", persist_directory=None)
    vs.add_chunks(
        sample_chunks, fake_embeddings.embed_documents([c.text for c in sample_chunks])
    )
    bm = BM25Index(persist_directory=None)
    bm.build(sample_chunks)
    return vs, bm, fake_embeddings


class TestBenchmarkRunner:

    def test_run_full(self, bench_components) -> None:  # type: ignore[no-untyped-def]
        from src.evaluation import HallucinationDetector
        from src.generation.llm_chain import AnswerGenerator
        from src.retrieval.retriever import HybridRetriever

        vs, bm, emb = bench_components
        llm = FakeLLMScripted(
            mapping={
                "Scope 1": "Le Scope 1 a baissé de 12% en 2023 [1].",
                "Scope 3": "Le Scope 3 représente 78% des émissions [1].",
                "femmes": "42% de femmes au management en 2023 [1].",
                "framework": "Le cadre TCFD est appliqué [1].",
                "neutralité": "Cible 2050 pour la neutralité carbone [1].",
            }
        )
        detector = HallucinationDetector(nli_scorer=FakeNLI(), embeddings=emb)
        generator = AnswerGenerator(llm=llm, evaluator=detector)
        retriever = HybridRetriever(embeddings=emb, vector_store=vs, bm25_index=bm)
        runner = BenchmarkRunner(retriever=retriever, generator=generator, top_k=3)

        dataset = get_sample_totalacme_dataset()
        results, agg = runner.run(dataset)

        assert len(results) == 5
        assert isinstance(agg, AggregateMetrics)
        # Au moins quelques bonnes réponses passent
        assert agg.number_recall >= 0.4
        assert agg.context_recall >= 0.4

    def test_export_report(self, bench_components, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
        from src.evaluation import HallucinationDetector
        from src.generation.llm_chain import AnswerGenerator
        from src.retrieval.retriever import HybridRetriever

        vs, bm, emb = bench_components
        llm = FakeLLMScripted(mapping={"Scope 1": "Scope 1 a baissé de 12% [1]."})
        detector = HallucinationDetector(nli_scorer=FakeNLI(), embeddings=emb)
        generator = AnswerGenerator(llm=llm, evaluator=detector)
        retriever = HybridRetriever(embeddings=emb, vector_store=vs, bm25_index=bm)
        runner = BenchmarkRunner(retriever=retriever, generator=generator, top_k=2)

        ds = EvalDataset(
            name="mini",
            examples=[
                EvalExample(
                    question="Quelle a été la baisse des émissions Scope 1 ?",
                    ground_truth="12%",
                    expected_numbers=["12"],
                    expected_keywords=["Scope 1"],
                    expected_chunks_contain=["Scope 1"],
                )
            ],
        )
        results, agg = runner.run(ds)
        out = export_report(
            dataset=ds, results=results, aggregated=agg, out_dir=tmp_path
        )
        assert out.exists()
        import json

        payload = json.loads(out.read_text(encoding="utf-8"))
        assert payload["dataset"]["name"] == "mini"
        assert payload["aggregate"]["n_examples"] == 1


# ============================== RAGAS wrapper ==============================


class TestRagasWrapper:

    def test_ragas_unavailable_returns_empty(self) -> None:
        # Si ragas n'est pas installé, run_ragas renvoie {}
        from src.evaluation.ragas_eval import run_ragas

        if ragas_available():
            pytest.skip("RAGAS installé : ce test couvre uniquement la branche fallback")
        out = run_ragas(["q"], [_ans("a [1].")], [[]], ["gt"])
        assert out == {}
