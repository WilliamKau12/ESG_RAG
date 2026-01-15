"""Tests du module retrieval : embeddings, vector store, BM25, hybrid retriever, reranker."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.ingestion.schemas import Chunk
from src.retrieval import (
    BM25Index,
    ChromaVectorStore,
    HybridRetriever,
    RetrievalMethod,
    RetrievalQuery,
    RetrievedChunk,
    maximal_marginal_relevance,
    reciprocal_rank_fusion,
    tokenize,
)
from src.retrieval.reranker import CrossEncoderReranker

# ============================== BM25 ==============================


class TestBM25:

    def test_tokenize_lowercase_and_punct(self) -> None:
        tokens = tokenize("L'EBITDA de TotalAcme : 12.4 M€ !")
        assert "ebitda" in tokens
        assert "totalacme" in tokens
        assert "!" not in tokens

    def test_tokenize_filters_short_tokens(self) -> None:
        assert "à" not in tokenize("à la maison")  # 1 char ignoré
        assert "la" in tokenize("à la maison")

    def test_build_and_search(self, sample_chunks: list[Chunk]) -> None:
        idx = BM25Index(persist_directory=None)
        idx.build(sample_chunks)
        results = idx.search("Scope émissions carbone TotalAcme", k=3)
        assert len(results) > 0
        assert all(isinstance(r, RetrievedChunk) for r in results)
        assert results[0].method == RetrievalMethod.SPARSE.value
        assert "TotalAcme" in results[0].chunk.text or "Scope" in results[0].chunk.text

    def test_persistence(self, sample_chunks: list[Chunk], tmp_path: Path) -> None:
        idx1 = BM25Index(persist_directory=tmp_path)
        idx1.build(sample_chunks)
        idx2 = BM25Index(persist_directory=tmp_path)
        assert len(idx2) == len(sample_chunks)
        results = idx2.search("EBITDA Acme", k=3)
        assert results and "Acme" in results[0].chunk.text

    def test_add_is_deduplicated(self, sample_chunks: list[Chunk]) -> None:
        idx = BM25Index(persist_directory=None)
        idx.build(sample_chunks)
        idx.add(sample_chunks)  # mêmes IDs
        assert len(idx) == len(sample_chunks)

    def test_empty_search_returns_empty(self) -> None:
        idx = BM25Index(persist_directory=None)
        assert idx.search("test", k=5) == []


# ============================== Vector store ==============================


class TestChromaVectorStore:

    def test_add_and_count(self, sample_chunks, fake_embeddings) -> None:  # type: ignore[no-untyped-def]
        vs = ChromaVectorStore(collection_name="test_add", persist_directory=None)
        vs.add_chunks(sample_chunks, fake_embeddings.embed_documents([c.text for c in sample_chunks]))
        assert vs.count() == len(sample_chunks)

    def test_search_returns_chunks(self, sample_chunks, fake_embeddings) -> None:  # type: ignore[no-untyped-def]
        vs = ChromaVectorStore(collection_name="test_search", persist_directory=None)
        vs.add_chunks(sample_chunks, fake_embeddings.embed_documents([c.text for c in sample_chunks]))
        q = fake_embeddings.embed_query("Scope émissions TotalAcme")
        results = vs.search(q, k=3)
        assert len(results) == 3
        assert all(isinstance(r, RetrievedChunk) for r in results)
        assert all(r.method == RetrievalMethod.DENSE.value for r in results)

    def test_metadata_filter(self, sample_chunks, fake_embeddings) -> None:  # type: ignore[no-untyped-def]
        vs = ChromaVectorStore(collection_name="test_filter", persist_directory=None)
        vs.add_chunks(sample_chunks, fake_embeddings.embed_documents([c.text for c in sample_chunks]))
        q = fake_embeddings.embed_query("any")
        results = vs.search(q, k=10, filters={"company": "Acme Corp"})
        assert results
        assert all(r.chunk.metadata["company"] == "Acme Corp" for r in results)

    def test_delete_document(self, sample_chunks, fake_embeddings) -> None:  # type: ignore[no-untyped-def]
        vs = ChromaVectorStore(collection_name="test_delete", persist_directory=None)
        vs.add_chunks(sample_chunks, fake_embeddings.embed_documents([c.text for c in sample_chunks]))
        n_deleted = vs.delete_document("doc1")
        assert n_deleted == 3
        assert vs.count() == 3

    def test_persistence_roundtrip(self, sample_chunks, fake_embeddings, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
        vs1 = ChromaVectorStore(collection_name="persist", persist_directory=tmp_path)
        vs1.add_chunks(sample_chunks, fake_embeddings.embed_documents([c.text for c in sample_chunks]))
        vs2 = ChromaVectorStore(collection_name="persist", persist_directory=tmp_path)
        assert vs2.count() == len(sample_chunks)
        chunks = vs2.all_chunks()
        assert {c.chunk_id for c in chunks} == {c.chunk_id for c in sample_chunks}

    def test_reset(self, sample_chunks, fake_embeddings) -> None:  # type: ignore[no-untyped-def]
        vs = ChromaVectorStore(collection_name="test_reset", persist_directory=None)
        vs.add_chunks(sample_chunks, fake_embeddings.embed_documents([c.text for c in sample_chunks]))
        vs.reset()
        assert vs.count() == 0


# ============================== Fusion / MMR ==============================


def _r(chunk_id: str, rank: int, score: float, method: RetrievalMethod = RetrievalMethod.DENSE) -> RetrievedChunk:
    chunk = Chunk(
        chunk_id=chunk_id,
        document_id="d",
        text=f"text-{chunk_id}",
        page_start=1,
        page_end=1,
        chunk_index=rank,
        is_table=False,
        metadata={},
    )
    return RetrievedChunk(chunk=chunk, score=score, rank=rank, method=method)


class TestRRF:

    def test_rrf_combines_lists(self) -> None:
        dense = [_r("a", 0, 0.9), _r("b", 1, 0.8)]
        sparse = [_r("b", 0, 0.7, RetrievalMethod.SPARSE), _r("c", 1, 0.6, RetrievalMethod.SPARSE)]
        fused = reciprocal_rank_fusion(dense, sparse, bm25_weight=0.5)
        ids = [r.chunk_id for r in fused]
        assert set(ids) == {"a", "b", "c"}
        # b apparaît dans les deux → meilleur score
        assert ids[0] == "b"

    def test_rrf_dense_only(self) -> None:
        dense = [_r("a", 0, 0.9)]
        fused = reciprocal_rank_fusion(dense, [], bm25_weight=0.5)
        assert [r.chunk_id for r in fused] == ["a"]


class TestMMR:

    def test_mmr_diversifies(self, fake_embeddings) -> None:  # type: ignore[no-untyped-def]
        # 3 candidats, dont 2 quasi-identiques
        candidates = [_r("a", 0, 0.9), _r("b", 1, 0.85), _r("c", 2, 0.4)]
        embeds = fake_embeddings.embed_documents(
            [
                "Acme revenue grew 15% in 2022 reaching USD 4.2 billion",
                "Acme revenue grew 15% in 2022 reaching USD 4.2 billion",
                "TotalAcme reduced its Scope 1 emissions by 12 percent",
            ]
        )
        q_emb = fake_embeddings.embed_query("Acme revenue 2022")
        result = maximal_marginal_relevance(q_emb, candidates, embeds, k=2, lambda_param=0.0)
        # Avec lambda=0 (diversité pure), les 2 résultats doivent être différents
        ids = [r.chunk_id for r in result]
        assert len(set(ids)) == 2

    def test_mmr_empty(self, fake_embeddings) -> None:  # type: ignore[no-untyped-def]
        assert maximal_marginal_relevance([0.0] * 64, [], [], k=3) == []

    def test_mmr_dimension_mismatch(self, fake_embeddings) -> None:  # type: ignore[no-untyped-def]
        with pytest.raises(ValueError):
            maximal_marginal_relevance([0.0] * 64, [_r("a", 0, 0.5)], [], k=1)


# ============================== HybridRetriever ==============================


class TestHybridRetriever:

    @pytest.fixture
    def retriever(self, sample_chunks, fake_embeddings) -> HybridRetriever:  # type: ignore[no-untyped-def]
        vs = ChromaVectorStore(collection_name="hybrid_test", persist_directory=None)
        vs.add_chunks(sample_chunks, fake_embeddings.embed_documents([c.text for c in sample_chunks]))
        bm = BM25Index(persist_directory=None)
        bm.build(sample_chunks)
        return HybridRetriever(embeddings=fake_embeddings, vector_store=vs, bm25_index=bm)

    def test_retrieve_basic(self, retriever: HybridRetriever) -> None:
        results = retriever.retrieve("Scope émissions TotalAcme")
        assert results
        assert any("TotalAcme" in r.text or "Scope" in r.text for r in results[:3])

    def test_retrieve_with_filter(self, retriever: HybridRetriever) -> None:
        q = RetrievalQuery(
            query="EBITDA revenue",
            top_k=3,
            filters={"company": "Acme Corp"},
            use_mmr=False,
        )
        results = retriever.retrieve(q)
        assert results
        assert all(r.chunk.metadata["company"] == "Acme Corp" for r in results)

    def test_retrieve_returns_at_most_k(self, retriever: HybridRetriever) -> None:
        q = RetrievalQuery(query="Acme", top_k=2)
        results = retriever.retrieve(q)
        assert len(results) <= 2

    def test_retrieve_french_query(self, retriever: HybridRetriever) -> None:
        results = retriever.retrieve("femmes management")
        assert results
        # Le chunk pertinent contient "42% femmes"
        assert any("femmes" in r.text.lower() for r in results)


# ============================== Reranker ==============================


class TestReranker:

    def test_reranker_graceful_when_model_unavailable(
        self, sample_chunks, fake_embeddings, monkeypatch
    ) -> None:  # type: ignore[no-untyped-def]
        # Simule un modèle qui ne se charge pas
        rr = CrossEncoderReranker(graceful=True)
        monkeypatch.setattr(rr, "_load_model", lambda: None)
        results = [
            RetrievedChunk(chunk=c, score=0.5, rank=i, method=RetrievalMethod.HYBRID)
            for i, c in enumerate(sample_chunks)
        ]
        out = rr.rerank("query", results, top_n=3)
        # Quand le modèle est indisponible, on retourne les top_n sans changer l'ordre
        assert len(out) == 3
        assert [o.chunk_id for o in out] == [r.chunk_id for r in results[:3]]

    def test_reranker_with_fake_model(
        self, sample_chunks, monkeypatch
    ) -> None:  # type: ignore[no-untyped-def]
        # Stub d'un cross-encoder qui retourne un score = longueur du texte
        class FakeCE:
            def predict(self, pairs, show_progress_bar=False):  # type: ignore[no-untyped-def]
                return [float(len(p[1])) for p in pairs]

        rr = CrossEncoderReranker(graceful=True)
        monkeypatch.setattr(rr, "_load_model", lambda: FakeCE())
        results = [
            RetrievedChunk(chunk=c, score=0.5, rank=i, method=RetrievalMethod.HYBRID)
            for i, c in enumerate(sample_chunks)
        ]
        out = rr.rerank("query", results, top_n=2)
        assert len(out) == 2
        # Le plus long texte doit être en tête
        longest = max(sample_chunks, key=lambda c: len(c.text)).chunk_id
        assert out[0].chunk_id == longest
        assert out[0].method == RetrievalMethod.RERANKED.value
        assert "rerank_score" in out[0].debug

    def test_reranker_empty_input(self) -> None:
        assert CrossEncoderReranker().rerank("q", []) == []
