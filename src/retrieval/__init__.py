"""Module retrieval : embeddings + vector store + BM25 + hybrid retriever + reranker."""

from src.retrieval.bm25 import BM25Index, tokenize
from src.retrieval.embeddings import (
    EmbeddingsProtocol,
    HuggingFaceE5Embeddings,
    get_embeddings,
)
from src.retrieval.exceptions import (
    BM25Error,
    EmbeddingError,
    RerankerError,
    RetrievalError,
    VectorStoreError,
)
from src.retrieval.reranker import CrossEncoderReranker, RerankerProtocol, get_reranker
from src.retrieval.retriever import (
    HybridRetriever,
    maximal_marginal_relevance,
    reciprocal_rank_fusion,
)
from src.retrieval.schemas import RetrievalMethod, RetrievalQuery, RetrievedChunk
from src.retrieval.vector_store import ChromaVectorStore, load_chunks_from_jsonl

__all__ = [
    "BM25Error",
    "BM25Index",
    "ChromaVectorStore",
    "CrossEncoderReranker",
    "EmbeddingError",
    "EmbeddingsProtocol",
    "HuggingFaceE5Embeddings",
    "HybridRetriever",
    "RerankerError",
    "RerankerProtocol",
    "RetrievalError",
    "RetrievalMethod",
    "RetrievalQuery",
    "RetrievedChunk",
    "VectorStoreError",
    "get_embeddings",
    "get_reranker",
    "load_chunks_from_jsonl",
    "maximal_marginal_relevance",
    "reciprocal_rank_fusion",
    "tokenize",
]
