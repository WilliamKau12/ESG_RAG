"""Tests end-to-end : PDF → ingestion → indexation → retrieval → génération → évaluation.

Le LLM et le NLI sont remplacés par des fakes pour des tests rapides et
reproducibles. Tout le reste passe par les vraies implémentations.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.api.dependencies import (
    get_answer_generator,
    get_bm25_index,
    get_embeddings,
    get_hallucination_detector,
    get_llm,
    get_reranker,
    get_retriever,
    get_vector_store,
    reset_singletons,
)
from src.api.main import create_app
from src.evaluation.hallucination_detector import HallucinationDetector
from src.generation.llm_chain import AnswerGenerator
from src.ingestion.pipeline import ingest_file
from src.retrieval.bm25 import BM25Index
from src.retrieval.index import index_chunks
from src.retrieval.reranker import CrossEncoderReranker
from src.retrieval.retriever import HybridRetriever
from src.retrieval.schemas import RetrievalQuery
from src.retrieval.vector_store import ChromaVectorStore

# ============================== Fakes ==============================


class FakeLLM:
    def __init__(self, response: str) -> None:
        self.response = response
        self.calls = 0

    def invoke(self, prompt: str) -> str:
        self.calls += 1
        return self.response

    def stream(self, prompt: str):  # type: ignore[no-untyped-def]
        yield self.response


class FakeNLI:
    def score_pairs(self, pairs):  # type: ignore[no-untyped-def]
        return [{"entailment": 0.9, "neutral": 0.05, "contradiction": 0.05} for _ in pairs]


# ============================== E2E modules directs ==============================


class TestE2EPipeline:

    def test_ingest_index_retrieve_generate(
        self, fr_esg_pdf: Path, fake_embeddings  # type: ignore[no-untyped-def]
    ) -> None:
        # 1. Ingestion
        doc, chunks = ingest_file(fr_esg_pdf)
        assert chunks, "Aucun chunk extrait"
        assert doc.metadata.company is not None
        assert doc.metadata.fiscal_year == 2023

        # 2. Indexation Chroma + BM25 in-memory
        vs = ChromaVectorStore(collection_name="e2e_test", persist_directory=None)
        bm = BM25Index(persist_directory=None)
        n_indexed = index_chunks(
            chunks, vector_store=vs, bm25_index=bm, embeddings=fake_embeddings
        )
        assert n_indexed == len(chunks)
        assert vs.count() == len(chunks)
        assert len(bm) == len(chunks)

        # 3. Retrieval hybride
        retriever = HybridRetriever(
            embeddings=fake_embeddings, vector_store=vs, bm25_index=bm
        )
        results = retriever.retrieve(
            RetrievalQuery(query="émissions Scope 1", top_k=3, use_mmr=False)
        )
        assert results, "Aucun résultat de retrieval"

        # 4. Génération avec FakeLLM + détecteur d'hallucinations
        llm = FakeLLM("Le Scope 1 a baissé de 12% en 2023 [1].")
        detector = HallucinationDetector(
            nli_scorer=FakeNLI(), embeddings=fake_embeddings
        )
        generator = AnswerGenerator(llm=llm, evaluator=detector)
        from src.generation.schemas import GenerationContext

        answer = generator.generate(
            GenerationContext(
                question="Quelles sont les émissions Scope 1 en 2023 ?",
                chunks=results,
                max_chunks=3,
            )
        )

        # 5. Assertions sur la réponse finale
        assert not answer.no_answer
        assert answer.citations, "Aucune citation extraite"
        assert "[Source:" in answer.answer_with_sources
        assert answer.confidence > 0.0
        report = answer.metadata.get("hallucination_report")
        assert report is not None
        assert "nli_score" in report
        assert "grounding_score" in report
        assert llm.calls == 1


# ============================== E2E API ==============================


@pytest.fixture
def populated_app(
    fr_esg_pdf: Path,
    fake_embeddings,  # type: ignore[no-untyped-def]
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[TestClient]:
    """App FastAPI avec une base réellement remplie depuis un PDF."""
    from src.config.settings import settings as gs

    monkeypatch.setattr(gs, "raw_dir", tmp_path / "raw")
    monkeypatch.setattr(gs, "processed_dir", tmp_path / "proc")

    reset_singletons()
    app = create_app()

    doc, chunks = ingest_file(fr_esg_pdf)
    vs = ChromaVectorStore(collection_name="e2e_api", persist_directory=None)
    bm = BM25Index(persist_directory=None)
    index_chunks(chunks, vector_store=vs, bm25_index=bm, embeddings=fake_embeddings)

    rr = CrossEncoderReranker(graceful=True)
    rr._failed = True  # type: ignore[attr-defined]
    detector = HallucinationDetector(nli_scorer=FakeNLI(), embeddings=fake_embeddings)
    llm = FakeLLM("Le Scope 1 a baissé de 12% en 2023 [1].")
    retriever = HybridRetriever(
        embeddings=fake_embeddings, vector_store=vs, bm25_index=bm
    )
    generator = AnswerGenerator(llm=llm, evaluator=detector)

    app.dependency_overrides[get_vector_store] = lambda: vs
    app.dependency_overrides[get_bm25_index] = lambda: bm
    app.dependency_overrides[get_embeddings] = lambda: fake_embeddings
    app.dependency_overrides[get_reranker] = lambda: rr
    app.dependency_overrides[get_llm] = lambda: llm
    app.dependency_overrides[get_hallucination_detector] = lambda: detector
    app.dependency_overrides[get_retriever] = lambda: retriever
    app.dependency_overrides[get_answer_generator] = lambda: generator

    with TestClient(app) as client:
        yield client

    reset_singletons()


class TestE2EAPI:

    def test_full_pipeline_through_api(self, populated_app: TestClient) -> None:
        # 1. État sain
        health = populated_app.get("/health").json()
        assert health["status"] == "ok"
        assert health["n_chunks_indexed"] > 0

        # 2. La requête doit retourner une réponse cohérente avec citations
        r = populated_app.post(
            "/query",
            json={
                "question": "Quelles sont les émissions Scope 1 de TotalAcme ?",
                "top_k": 3,
                "use_rerank": False,
            },
        )
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["no_answer"] is False
        assert body["citations"], "L'API n'a renvoyé aucune citation"
        assert "[Source:" in body["answer"]
        assert body["hallucination_report"] is not None

        # 3. Stats reflètent le contenu
        stats = populated_app.get("/stats").json()
        assert stats["n_chunks"] > 0
        # Le document détecté en français
        assert stats["languages"].get("fr", 0) > 0
