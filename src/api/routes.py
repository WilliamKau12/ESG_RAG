"""Endpoints de l'API ESG_RAG."""

from __future__ import annotations

import asyncio
import json
import shutil
import tempfile
from collections import Counter
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from sse_starlette.sse import EventSourceResponse

from src.api.dependencies import (
    get_answer_generator,
    get_bm25_index,
    get_embeddings,
    get_hallucination_detector,
    get_llm,
    get_reranker,
    get_retriever,
    get_vector_store,
)
from src.api.exceptions import APIError
from src.api.schemas import (
    ComponentStatus,
    DeleteResponse,
    DocumentInfo,
    DocumentListResponse,
    HealthResponse,
    IngestResponse,
    QueryRequest,
    QueryResponse,
)
from src.config.logging import get_logger
from src.config.settings import settings
from src.evaluation.hallucination_detector import HallucinationDetector
from src.generation.llm_chain import AnswerGenerator, LLMProtocol
from src.generation.prompts import build_prompt, domain_for_chunks
from src.generation.schemas import AnswerDomain, GenerationContext
from src.ingestion.pipeline import ingest_file, persist_chunks
from src.retrieval.bm25 import BM25Index
from src.retrieval.embeddings import EmbeddingsProtocol
from src.retrieval.index import index_chunks
from src.retrieval.reranker import RerankerProtocol
from src.retrieval.retriever import HybridRetriever
from src.retrieval.schemas import RetrievalQuery
from src.retrieval.vector_store import ChromaVectorStore

logger = get_logger(__name__)

router = APIRouter()


# ============================== /health ==============================


@router.get("/health", response_model=HealthResponse, tags=["status"])
def health(
    vs: Annotated[ChromaVectorStore, Depends(get_vector_store)],
    bm: Annotated[BM25Index, Depends(get_bm25_index)],
) -> HealthResponse:
    """État des composants principaux."""
    components: dict[str, ComponentStatus] = {}
    n_chunks = 0
    docs: list[str] = []
    try:
        n_chunks = vs.count()
        docs = vs.list_documents()
        components["chromadb"] = ComponentStatus(status="ok", detail=f"{n_chunks} chunks")
    except Exception as exc:
        components["chromadb"] = ComponentStatus(status="down", detail=str(exc))
    components["bm25"] = ComponentStatus(status="ok", detail=f"{len(bm)} chunks")

    overall = "ok" if all(c.status == "ok" for c in components.values()) else "degraded"
    return HealthResponse(
        status=overall,
        n_chunks_indexed=n_chunks,
        n_documents=len(docs),
        components=components,
    )


# ============================== /documents ==============================


@router.get("/documents", response_model=DocumentListResponse, tags=["documents"])
def list_documents(
    vs: Annotated[ChromaVectorStore, Depends(get_vector_store)],
) -> DocumentListResponse:
    """Liste les documents indexés (agrégation par document_id)."""
    chunks = vs.all_chunks()
    by_doc: dict[str, list] = {}
    for c in chunks:
        by_doc.setdefault(c.document_id, []).append(c)

    docs: list[DocumentInfo] = []
    for doc_id, items in by_doc.items():
        first = items[0]
        meta = first.metadata
        docs.append(
            DocumentInfo(
                document_id=doc_id,
                n_chunks=len(items),
                title=meta.get("title"),
                company=meta.get("company"),
                fiscal_year=meta.get("fiscal_year"),
                document_type=meta.get("document_type"),
                language=meta.get("language"),
                source_path=meta.get("source_path"),
            )
        )
    return DocumentListResponse(
        n_documents=len(docs),
        n_chunks_total=sum(d.n_chunks for d in docs),
        documents=sorted(docs, key=lambda d: (d.company or "", d.fiscal_year or 0)),
    )


@router.delete(
    "/documents/{document_id}",
    response_model=DeleteResponse,
    tags=["documents"],
)
def delete_document(
    document_id: str,
    vs: Annotated[ChromaVectorStore, Depends(get_vector_store)],
) -> DeleteResponse:
    """Supprime tous les chunks d'un document du vector store."""
    n = vs.delete_document(document_id)
    if n == 0:
        raise APIError(
            f"Document '{document_id}' introuvable.",
            status_code=status.HTTP_404_NOT_FOUND,
        )
    return DeleteResponse(document_id=document_id, n_chunks_deleted=n)


# ============================== /ingest ==============================


@router.post(
    "/ingest",
    response_model=IngestResponse,
    tags=["ingestion"],
    status_code=status.HTTP_201_CREATED,
)
async def ingest_pdf(
    vs: Annotated[ChromaVectorStore, Depends(get_vector_store)],
    bm: Annotated[BM25Index, Depends(get_bm25_index)],
    embeddings: Annotated[EmbeddingsProtocol, Depends(get_embeddings)],
    file: UploadFile = File(..., description="Fichier PDF à ingérer"),
) -> IngestResponse:
    """Upload un PDF, l'ingère et l'indexe dans Chroma + BM25."""
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise APIError(
            "Seuls les fichiers .pdf sont acceptés.",
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
        )

    settings.raw_dir.mkdir(parents=True, exist_ok=True)
    target = settings.raw_dir / Path(file.filename).name

    # Stockage temporaire pour éviter la corruption en cas de gros upload
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        contents = await file.read()
        tmp.write(contents)
        tmp_path = Path(tmp.name)

    try:
        shutil.move(str(tmp_path), str(target))
        doc, chunks = ingest_file(target)
        if not chunks:
            raise APIError(
                f"Aucun chunk extrait depuis {target.name}",
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            )
        persist_chunks(chunks, document_id=doc.metadata.file_hash)
        n_indexed = index_chunks(
            chunks, vector_store=vs, bm25_index=bm, embeddings=embeddings
        )
    finally:
        if tmp_path.exists():
            tmp_path.unlink()

    return IngestResponse(
        filename=target.name,
        document_id=doc.metadata.file_hash,
        n_chunks=len(chunks),
        n_indexed=n_indexed,
        metadata=doc.metadata,
    )


# ============================== /query ==============================


def _retrieve_and_rerank(
    request: QueryRequest,
    retriever: HybridRetriever,
    reranker: RerankerProtocol,
):  # type: ignore[no-untyped-def]
    query = RetrievalQuery(
        query=request.question,
        top_k=max(request.top_k * 3, 10),
        filters=request.filters or {},
        use_mmr=True,
        use_reranker=request.use_rerank,
    )
    candidates = retriever.retrieve(query)
    if request.use_rerank and candidates:
        candidates = reranker.rerank(request.question, candidates, top_n=request.top_k)
    else:
        candidates = candidates[: request.top_k]
    return candidates


@router.post("/query", response_model=QueryResponse, tags=["query"])
def query(
    request: QueryRequest,
    vs: Annotated[ChromaVectorStore, Depends(get_vector_store)],
    retriever: Annotated[HybridRetriever, Depends(get_retriever)],
    reranker: Annotated[RerankerProtocol, Depends(get_reranker)],
    generator: Annotated[AnswerGenerator, Depends(get_answer_generator)],
) -> QueryResponse:
    """Pipeline RAG complet : retrieve → rerank → generate → (évaluation)."""
    if vs.count() == 0:
        raise APIError(
            "La base vectorielle est vide. Ingère d'abord des PDFs via POST /ingest.",
            status_code=status.HTTP_409_CONFLICT,
        )

    candidates = _retrieve_and_rerank(request, retriever, reranker)

    # Override les flags d'évaluation au niveau de la requête
    generator_with_flags = AnswerGenerator(
        llm=generator.llm,
        evaluator=generator.evaluator if request.use_evaluation else None,
        run_self_consistency=request.use_self_consistency,
    )

    domain = AnswerDomain(request.domain) if isinstance(request.domain, str) else request.domain
    answer = generator_with_flags.generate(
        GenerationContext(
            question=request.question,
            chunks=candidates,
            domain=domain,
            max_chunks=request.top_k,
        )
    )
    return QueryResponse.from_generated(answer)


# ============================== /query/stream (SSE) ==============================


@router.post("/query/stream", tags=["query"])
async def query_stream(
    request: QueryRequest,
    vs: Annotated[ChromaVectorStore, Depends(get_vector_store)],
    retriever: Annotated[HybridRetriever, Depends(get_retriever)],
    reranker: Annotated[RerankerProtocol, Depends(get_reranker)],
    llm: Annotated[LLMProtocol, Depends(get_llm)],
    detector: Annotated[HallucinationDetector, Depends(get_hallucination_detector)],
):  # type: ignore[no-untyped-def]
    """Stream SSE de la réponse, puis citations + report en final.

    Events :
        - ``token``    : un fragment de texte du LLM
        - ``done``     : payload final (citations, sources, report)
        - ``error``    : message d'erreur
    """
    if vs.count() == 0:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="La base vectorielle est vide.",
        )

    candidates = _retrieve_and_rerank(request, retriever, reranker)
    domain = (
        AnswerDomain(request.domain)
        if isinstance(request.domain, str)
        else request.domain
    )
    if domain == AnswerDomain.GENERAL:
        domain = domain_for_chunks(candidates)
    prompt = build_prompt(
        request.question, candidates, domain=domain, max_chunks=request.top_k
    )

    async def event_generator():  # type: ignore[no-untyped-def]
        loop = asyncio.get_event_loop()
        try:
            collected: list[str] = []
            it = await loop.run_in_executor(None, lambda: iter(llm.stream(prompt)))
            while True:
                try:
                    chunk = await loop.run_in_executor(None, next, it, None)
                except StopIteration:
                    break
                if chunk is None:
                    break
                collected.append(str(chunk))
                yield {"event": "token", "data": str(chunk)}

            raw = "".join(collected)

            # Construction synchrone du `GeneratedAnswer` final via un AnswerGenerator
            # qui n'invoque PAS le LLM (réponse déjà streamée).
            class _Replay:
                def invoke(self, _: str) -> str:
                    return raw

                def stream(self, _: str):  # type: ignore[no-untyped-def]
                    yield raw

            gen = AnswerGenerator(
                llm=_Replay(),
                evaluator=detector if request.use_evaluation else None,
                run_self_consistency=False,
            )
            answer = gen.generate(
                GenerationContext(
                    question=request.question,
                    chunks=candidates,
                    domain=domain,
                    max_chunks=request.top_k,
                )
            )
            payload = QueryResponse.from_generated(answer).model_dump()
            yield {"event": "done", "data": json.dumps(payload, ensure_ascii=False)}
        except Exception as exc:
            logger.error("api.stream_error", error=str(exc))
            yield {"event": "error", "data": str(exc)}

    return EventSourceResponse(event_generator())


# ============================== /stats ==============================


@router.get("/stats", tags=["status"])
def stats(
    vs: Annotated[ChromaVectorStore, Depends(get_vector_store)],
) -> dict:  # type: ignore[type-arg]
    """Statistiques rapides sur la base indexée."""
    chunks = vs.all_chunks()
    languages = Counter(c.metadata.get("language") for c in chunks)
    types = Counter(c.metadata.get("document_type") for c in chunks)
    companies = Counter(c.metadata.get("company") for c in chunks if c.metadata.get("company"))
    return {
        "n_chunks": len(chunks),
        "n_documents": len({c.document_id for c in chunks}),
        "languages": dict(languages),
        "document_types": dict(types),
        "top_companies": dict(companies.most_common(10)),
    }
