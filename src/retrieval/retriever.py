"""Retriever hybride : dense (Chroma) + sparse (BM25), avec MMR pour la diversité.

Fusion : Reciprocal Rank Fusion (RRF) — robuste et insensible à l'échelle des
scores. La pondération est appliquée sur les rangs RRF si l'utilisateur souhaite
favoriser une source.
"""

from __future__ import annotations

import math
from typing import Any

from src.config.logging import get_logger
from src.config.settings import settings
from src.ingestion.schemas import Chunk
from src.retrieval.bm25 import BM25Index
from src.retrieval.embeddings import EmbeddingsProtocol
from src.retrieval.schemas import RetrievalMethod, RetrievalQuery, RetrievedChunk
from src.retrieval.vector_store import ChromaVectorStore

logger = get_logger(__name__)

RRF_K = 60  # constante standard


def _cosine(a: list[float], b: list[float]) -> float:
    num = sum(x * y for x, y in zip(a, b, strict=False))
    da = math.sqrt(sum(x * x for x in a))
    db = math.sqrt(sum(x * x for x in b))
    if da == 0 or db == 0:
        return 0.0
    return num / (da * db)


def reciprocal_rank_fusion(
    dense: list[RetrievedChunk],
    sparse: list[RetrievedChunk],
    *,
    bm25_weight: float = 0.4,
    k: int = RRF_K,
) -> list[RetrievedChunk]:
    """Fusionne deux listes par RRF pondéré.

    Args:
        dense: résultats du retriever dense.
        sparse: résultats du retriever sparse (BM25).
        bm25_weight: poids attribué au signal sparse (entre 0 et 1).
        k: constante RRF.

    Returns:
        Chunks fusionnés et re-rankés.
    """
    dense_weight = 1.0 - bm25_weight
    scores: dict[str, float] = {}
    chunks_by_id: dict[str, Chunk] = {}
    debug: dict[str, dict[str, Any]] = {}

    for r in dense:
        cid = r.chunk_id
        scores[cid] = scores.get(cid, 0.0) + dense_weight / (k + r.rank + 1)
        chunks_by_id[cid] = r.chunk
        debug.setdefault(cid, {})["dense_rank"] = r.rank
        debug[cid]["dense_score"] = r.score

    for r in sparse:
        cid = r.chunk_id
        scores[cid] = scores.get(cid, 0.0) + bm25_weight / (k + r.rank + 1)
        chunks_by_id[cid] = r.chunk
        debug.setdefault(cid, {})["sparse_rank"] = r.rank
        debug[cid]["sparse_score"] = r.score

    ranked_ids = sorted(scores, key=lambda cid: scores[cid], reverse=True)
    return [
        RetrievedChunk(
            chunk=chunks_by_id[cid],
            score=scores[cid],
            rank=i,
            method=RetrievalMethod.HYBRID,
            debug=debug.get(cid, {}),
        )
        for i, cid in enumerate(ranked_ids)
    ]


def maximal_marginal_relevance(
    query_embedding: list[float],
    candidates: list[RetrievedChunk],
    candidate_embeddings: list[list[float]],
    *,
    k: int,
    lambda_param: float = 0.5,
) -> list[RetrievedChunk]:
    """Sélectionne k éléments via MMR pour favoriser la diversité.

    Args:
        query_embedding: embedding de la requête.
        candidates: candidats (déjà ordonnés par pertinence initiale).
        candidate_embeddings: embeddings alignés avec ``candidates``.
        k: nombre de résultats à conserver.
        lambda_param: poids relevance vs diversité (1.0 = pure relevance).
    """
    if not candidates or k <= 0:
        return []
    if len(candidates) != len(candidate_embeddings):
        raise ValueError("candidates et candidate_embeddings doivent avoir la même longueur")

    relevance = [_cosine(query_embedding, e) for e in candidate_embeddings]
    selected_idx: list[int] = []
    remaining = set(range(len(candidates)))

    for _ in range(min(k, len(candidates))):
        if not selected_idx:
            best = max(remaining, key=lambda i: relevance[i])
            selected_idx.append(best)
            remaining.remove(best)
            continue
        best_score = -math.inf
        best_i = next(iter(remaining))
        for i in remaining:
            div = max(_cosine(candidate_embeddings[i], candidate_embeddings[s]) for s in selected_idx)
            score = lambda_param * relevance[i] - (1.0 - lambda_param) * div
            if score > best_score:
                best_score = score
                best_i = i
        selected_idx.append(best_i)
        remaining.remove(best_i)

    return [
        RetrievedChunk(
            chunk=candidates[i].chunk,
            score=relevance[i],
            rank=new_rank,
            method=candidates[i].method,
            debug={**candidates[i].debug, "mmr": True},
        )
        for new_rank, i in enumerate(selected_idx)
    ]


class HybridRetriever:
    """Combine dense (Chroma), sparse (BM25), MMR (optionnel)."""

    def __init__(
        self,
        embeddings: EmbeddingsProtocol,
        vector_store: ChromaVectorStore,
        bm25_index: BM25Index | None = None,
    ) -> None:
        self.embeddings = embeddings
        self.vector_store = vector_store
        self.bm25_index = bm25_index

    def retrieve(self, query: str | RetrievalQuery) -> list[RetrievedChunk]:
        """Effectue une recherche hybride (sans reranker)."""
        if isinstance(query, str):
            query = RetrievalQuery(query=query, top_k=settings.retrieval_top_k)

        # Sur-tirage pour avoir de la matière à fusionner / rerank
        oversample = max(query.top_k * 3, 20)

        query_emb = self.embeddings.embed_query(query.query)
        dense_results = self.vector_store.search(
            query_embedding=query_emb,
            k=oversample,
            filters=query.filters or None,
        )

        sparse_results: list[RetrievedChunk] = []
        if self.bm25_index is not None and len(self.bm25_index) > 0 and settings.retrieval_use_hybrid:
            sparse_results = self.bm25_index.search(query.query, k=oversample)
            # filtrer manuellement par metadata si filtres fournis
            if query.filters:
                sparse_results = _apply_metadata_filters(sparse_results, query.filters)

        if sparse_results:
            fused = reciprocal_rank_fusion(
                dense_results,
                sparse_results,
                bm25_weight=settings.retrieval_bm25_weight,
            )
        else:
            fused = dense_results

        if not fused:
            return []

        if query.use_mmr and settings.retrieval_use_mmr and len(fused) > 1:
            embeddings = self.embeddings.embed_documents([c.text for c in fused])
            fused = maximal_marginal_relevance(
                query_embedding=query_emb,
                candidates=fused,
                candidate_embeddings=embeddings,
                k=query.top_k,
                lambda_param=settings.retrieval_mmr_lambda,
            )
        else:
            fused = fused[: query.top_k]

        logger.info(
            "retrieval.done",
            query=query.query[:80],
            n_dense=len(dense_results),
            n_sparse=len(sparse_results),
            n_results=len(fused),
        )
        return fused


def _apply_metadata_filters(
    results: list[RetrievedChunk], filters: dict[str, Any]
) -> list[RetrievedChunk]:
    out = []
    for r in results:
        meta = r.chunk.metadata
        if all(meta.get(k) == v for k, v in filters.items() if v is not None):
            out.append(r)
    # ré-ordonner les rangs
    return [
        RetrievedChunk(
            chunk=r.chunk, score=r.score, rank=i, method=r.method, debug=r.debug
        )
        for i, r in enumerate(out)
    ]
