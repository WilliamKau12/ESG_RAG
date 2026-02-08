"""Tests de l'API FastAPI avec injection de fakes via dependency_overrides."""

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
from src.ingestion.schemas import Chunk
from src.retrieval.bm25 import BM25Index
from src.retrieval.reranker import CrossEncoderReranker
from src.retrieval.retriever import HybridRetriever
from src.retrieval.vector_store import ChromaVectorStore

# ============================== Fakes / fixtures ==============================


class FakeLLM:
    def __init__(self, response: str = "Réponse factice [1].") -> None:
        self.response = response

    def invoke(self, prompt: str) -> str:
        return self.response

    def stream(self, prompt: str) -> Iterator[str]:
        for word in self.response.split():
            yield word + " "


class FakeNLI:
    def score_pairs(self, pairs):  # type: ignore[no-untyped-def]
        return [
            {"entailment": 0.9, "neutral": 0.05, "contradiction": 0.05} for _ in pairs
        ]


@pytest.fixture
def populated_store(sample_chunks: list[Chunk], fake_embeddings) -> ChromaVectorStore:  # type: ignore[no-untyped-def]
    vs = ChromaVectorStore(collection_name="api_test", persist_directory=None)
    vs.add_chunks(
        sample_chunks,
        fake_embeddings.embed_documents([c.text for c in sample_chunks]),
    )
    return vs


@pytest.fixture
def populated_bm25(sample_chunks: list[Chunk]) -> BM25Index:
    bm = BM25Index(persist_directory=None)
    bm.build(sample_chunks)
    return bm


@pytest.fixture
def fake_reranker() -> CrossEncoderReranker:
    rr = CrossEncoderReranker(graceful=True)
    # On force le fallback (pas de rerank effectif)
    rr._failed = True  # type: ignore[attr-defined]
    return rr


@pytest.fixture
def client(
    populated_store: ChromaVectorStore,
    populated_bm25: BM25Index,
    fake_embeddings,  # type: ignore[no-untyped-def]
    fake_reranker: CrossEncoderReranker,
) -> Iterator[TestClient]:
    reset_singletons()
    app = create_app()

    fake_llm = FakeLLM(
        "Le Scope 1 de TotalAcme a baissé de 12% en 2023 [1]. "
        "Le Scope 3 représente 78% des émissions [2]."
    )
    detector = HallucinationDetector(
        nli_scorer=FakeNLI(), embeddings=fake_embeddings
    )
    retriever = HybridRetriever(
        embeddings=fake_embeddings,
        vector_store=populated_store,
        bm25_index=populated_bm25,
    )
    generator = AnswerGenerator(llm=fake_llm, evaluator=detector)

    app.dependency_overrides[get_vector_store] = lambda: populated_store
    app.dependency_overrides[get_bm25_index] = lambda: populated_bm25
    app.dependency_overrides[get_embeddings] = lambda: fake_embeddings
    app.dependency_overrides[get_reranker] = lambda: fake_reranker
    app.dependency_overrides[get_llm] = lambda: fake_llm
    app.dependency_overrides[get_hallucination_detector] = lambda: detector
    app.dependency_overrides[get_retriever] = lambda: retriever
    app.dependency_overrides[get_answer_generator] = lambda: generator

    with TestClient(app) as c:
        yield c

    reset_singletons()


# ============================== /health ==============================


class TestHealth:

    def test_health_ok(self, client: TestClient) -> None:
        r = client.get("/health")
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "ok"
        assert body["n_chunks_indexed"] > 0
        assert body["components"]["chromadb"]["status"] == "ok"
        assert body["components"]["bm25"]["status"] == "ok"

    def test_root_redirects_to_docs(self, client: TestClient) -> None:
        r = client.get("/", follow_redirects=False)
        assert r.status_code in (307, 308)
        assert r.headers["location"].endswith("/docs")


# ============================== /documents ==============================


class TestDocuments:

    def test_list_documents(self, client: TestClient) -> None:
        r = client.get("/documents")
        assert r.status_code == 200
        body = r.json()
        assert body["n_documents"] >= 1
        assert any(d["company"] == "TotalAcme" for d in body["documents"])

    def test_delete_document_not_found(self, client: TestClient) -> None:
        r = client.delete("/documents/inexistant")
        assert r.status_code == 404

    def test_delete_document_ok(self, client: TestClient) -> None:
        r = client.delete("/documents/doc1")
        assert r.status_code == 200
        body = r.json()
        assert body["n_chunks_deleted"] == 3


# ============================== /query ==============================


class TestQuery:

    def test_query_basic(self, client: TestClient) -> None:
        r = client.post(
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
        assert body["citations"]
        assert "[Source:" in body["answer"]
        assert body["confidence"] > 0
        assert body["hallucination_report"] is not None

    def test_query_validates_input(self, client: TestClient) -> None:
        r = client.post("/query", json={"question": "", "top_k": 3})
        assert r.status_code == 422

    def test_query_with_filters(self, client: TestClient) -> None:
        r = client.post(
            "/query",
            json={
                "question": "Quelles infos sur Acme ?",
                "top_k": 3,
                "filters": {"company": "Acme Corp"},
                "use_rerank": False,
            },
        )
        assert r.status_code == 200
        body = r.json()
        assert body["no_answer"] is False or body["citations"]

    def test_query_disable_evaluation(self, client: TestClient) -> None:
        r = client.post(
            "/query",
            json={
                "question": "Question test",
                "top_k": 3,
                "use_evaluation": False,
                "use_rerank": False,
            },
        )
        assert r.status_code == 200
        body = r.json()
        assert body["hallucination_report"] is None

    def test_query_no_chunks_returns_409(
        self, client: TestClient, populated_store: ChromaVectorStore
    ) -> None:
        populated_store.reset()
        r = client.post("/query", json={"question": "X", "top_k": 3})
        assert r.status_code == 409


# ============================== /ingest ==============================


class TestIngest:

    def test_ingest_invalid_extension(self, client: TestClient, tmp_path: Path) -> None:
        f = tmp_path / "fake.txt"
        f.write_text("hello")
        with f.open("rb") as fh:
            r = client.post("/ingest", files={"file": ("fake.txt", fh, "text/plain")})
        assert r.status_code == 415

    def test_ingest_pdf(
        self,
        client: TestClient,
        fr_esg_pdf: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from src.config.settings import settings as global_settings

        monkeypatch.setattr(global_settings, "raw_dir", tmp_path / "raw")
        monkeypatch.setattr(global_settings, "processed_dir", tmp_path / "proc")
        with fr_esg_pdf.open("rb") as fh:
            r = client.post(
                "/ingest", files={"file": (fr_esg_pdf.name, fh, "application/pdf")}
            )
        assert r.status_code == 201, r.text
        body = r.json()
        assert body["filename"] == fr_esg_pdf.name
        assert body["n_chunks"] > 0
        assert body["n_indexed"] == body["n_chunks"]
        assert body["metadata"]["language"] == "fr"


# ============================== /stats ==============================


class TestStats:

    def test_stats_returns_breakdown(self, client: TestClient) -> None:
        r = client.get("/stats")
        assert r.status_code == 200
        body = r.json()
        assert body["n_chunks"] > 0
        assert "languages" in body
        assert "document_types" in body
        assert "TotalAcme" in body["top_companies"]
