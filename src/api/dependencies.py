"""Singletons partagés entre les endpoints (cachés via lru_cache).

Ces factories sont utilisables soit directement, soit injectées via FastAPI
``Depends``. Pour les tests, on les remplace via ``app.dependency_overrides``.
"""

from __future__ import annotations

from functools import lru_cache

from src.evaluation.hallucination_detector import HallucinationDetector
from src.generation.llm_chain import AnswerGenerator, LLMProtocol, OllamaLLM
from src.retrieval.bm25 import BM25Index
from src.retrieval.embeddings import EmbeddingsProtocol, HuggingFaceE5Embeddings
from src.retrieval.reranker import CrossEncoderReranker, RerankerProtocol
from src.retrieval.retriever import HybridRetriever
from src.retrieval.vector_store import ChromaVectorStore


@lru_cache
def get_vector_store() -> ChromaVectorStore:
    return ChromaVectorStore()


@lru_cache
def get_bm25_index() -> BM25Index:
    return BM25Index()


@lru_cache
def get_embeddings() -> EmbeddingsProtocol:
    return HuggingFaceE5Embeddings()


@lru_cache
def get_reranker() -> RerankerProtocol:
    return CrossEncoderReranker(graceful=True)


@lru_cache
def get_llm() -> LLMProtocol:
    return OllamaLLM()


@lru_cache
def get_hallucination_detector() -> HallucinationDetector:
    return HallucinationDetector(embeddings=get_embeddings())


@lru_cache
def get_retriever() -> HybridRetriever:
    return HybridRetriever(
        embeddings=get_embeddings(),
        vector_store=get_vector_store(),
        bm25_index=get_bm25_index(),
    )


@lru_cache
def get_answer_generator() -> AnswerGenerator:
    return AnswerGenerator(llm=get_llm(), evaluator=get_hallucination_detector())


def reset_singletons() -> None:
    """Vide les caches (utile pour les tests)."""
    for fn in (
        get_vector_store,
        get_bm25_index,
        get_embeddings,
        get_reranker,
        get_llm,
        get_hallucination_detector,
        get_retriever,
        get_answer_generator,
    ):
        fn.cache_clear()
