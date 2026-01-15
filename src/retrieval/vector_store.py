"""Wrapper minimal autour de ChromaDB (persistant ou en mémoire).

On gère les chunks via leurs `chunk_id` comme clés stables, et on stocke
toutes les métadonnées plates (compatibles ChromaDB) plus le texte brut
dans `documents`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import chromadb
from chromadb.api import ClientAPI
from chromadb.config import Settings as ChromaSettings

from src.config.logging import get_logger
from src.config.settings import settings
from src.ingestion.schemas import Chunk
from src.retrieval.exceptions import VectorStoreError
from src.retrieval.schemas import RetrievalMethod, RetrievedChunk

logger = get_logger(__name__)

# Métadonnées « techniques » pour reconstruire un Chunk à partir d'un row Chroma
_RESERVED_KEYS = {"chunk_id", "document_id", "page_start", "page_end", "chunk_index", "is_table"}


def _build_client(persist_directory: Path | None) -> ClientAPI:
    """Crée un client Chroma persistant ou éphémère."""
    if persist_directory is None:
        return chromadb.EphemeralClient(settings=ChromaSettings(anonymized_telemetry=False))
    persist_directory.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(
        path=str(persist_directory),
        settings=ChromaSettings(anonymized_telemetry=False),
    )


class ChromaVectorStore:
    """Wrapper haut-niveau autour d'une collection ChromaDB."""

    def __init__(
        self,
        collection_name: str | None = None,
        persist_directory: Path | None | str = "default",
        distance: str | None = None,
    ) -> None:
        self.collection_name = collection_name or settings.chroma_collection_name
        if persist_directory == "default":
            self.persist_directory: Path | None = settings.vector_db_dir
        elif persist_directory is None:
            self.persist_directory = None
        else:
            self.persist_directory = Path(persist_directory)
        self.distance = distance or settings.chroma_distance
        self._client = _build_client(self.persist_directory)
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": self.distance},
        )
        logger.info(
            "vectorstore.ready",
            collection=self.collection_name,
            persist=str(self.persist_directory) if self.persist_directory else "memory",
            count=self.count(),
        )

    # ---------------------- mutations ----------------------

    def add_chunks(
        self, chunks: list[Chunk], embeddings: list[list[float]]
    ) -> None:
        if not chunks:
            return
        if len(chunks) != len(embeddings):
            raise VectorStoreError(
                f"Mismatch chunks ({len(chunks)}) / embeddings ({len(embeddings)})"
            )
        ids = [c.chunk_id for c in chunks]
        documents = [c.text for c in chunks]
        metadatas = [self._build_metadata(c) for c in chunks]
        try:
            self._collection.upsert(
                ids=ids,
                embeddings=embeddings,
                documents=documents,
                metadatas=metadatas,
            )
        except Exception as exc:
            raise VectorStoreError(f"Échec d'ajout dans Chroma: {exc}") from exc

    def delete_document(self, document_id: str) -> int:
        """Supprime tous les chunks d'un document. Retourne le nombre supprimé."""
        try:
            existing = self._collection.get(where={"document_id": document_id}, include=[])
            ids = existing.get("ids", [])
            if ids:
                self._collection.delete(ids=ids)
            return len(ids)
        except Exception as exc:
            raise VectorStoreError(f"Échec de suppression: {exc}") from exc

    def reset(self) -> None:
        """Recrée la collection (utile pour les tests / réindexation)."""
        try:
            self._client.delete_collection(self.collection_name)
        except Exception:
            pass  # collection peut ne pas exister
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": self.distance},
        )

    # ---------------------- lecture ----------------------

    def count(self) -> int:
        try:
            return int(self._collection.count())
        except Exception:
            return 0

    def list_documents(self) -> list[str]:
        """Renvoie la liste unique des document_id présents."""
        rows = self._collection.get(include=["metadatas"])
        ids = {m.get("document_id") for m in rows.get("metadatas", []) if m}
        return sorted(d for d in ids if d)

    def search(
        self,
        query_embedding: list[float],
        k: int = 10,
        filters: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]:
        """Recherche dense top-k avec filtres optionnels."""
        where = self._build_where(filters)
        try:
            res = self._collection.query(
                query_embeddings=[query_embedding],
                n_results=k,
                where=where,
                include=["documents", "metadatas", "distances"],
            )
        except Exception as exc:
            raise VectorStoreError(f"Échec de la requête Chroma: {exc}") from exc
        return self._results_to_chunks(res)

    # ---------------------- internals ----------------------

    @staticmethod
    def _build_metadata(chunk: Chunk) -> dict[str, Any]:
        meta = chunk.to_langchain_metadata()
        # Chroma rejette les valeurs None : on convertit en chaîne vide
        return {k: ("" if v is None else v) for k, v in meta.items()}

    @staticmethod
    def _build_where(filters: dict[str, Any] | None) -> dict[str, Any] | None:
        """Construit un filtre Chroma. Si plusieurs clés → AND."""
        if not filters:
            return None
        conditions = [{k: v} for k, v in filters.items() if v is not None]
        if not conditions:
            return None
        if len(conditions) == 1:
            return conditions[0]
        return {"$and": conditions}

    @staticmethod
    def _results_to_chunks(res: dict[str, Any]) -> list[RetrievedChunk]:
        ids = res.get("ids", [[]])[0]
        documents = res.get("documents", [[]])[0]
        metadatas = res.get("metadatas", [[]])[0]
        distances = res.get("distances", [[]])[0]

        chunks: list[RetrievedChunk] = []
        for rank, (cid, doc, meta, dist) in enumerate(
            zip(ids, documents, metadatas, distances, strict=False)
        ):
            chunk = ChromaVectorStore._row_to_chunk(cid, doc, meta or {})
            score = 1.0 - float(dist) if dist is not None else 0.0  # cosine: 1 - distance
            chunks.append(
                RetrievedChunk(
                    chunk=chunk,
                    score=score,
                    rank=rank,
                    method=RetrievalMethod.DENSE,
                    debug={"distance": float(dist) if dist is not None else None},
                )
            )
        return chunks

    @staticmethod
    def _row_to_chunk(chunk_id: str, document: str, meta: dict[str, Any]) -> Chunk:
        # Reconvertit "" en None pour les champs metadata
        cleaned_meta: dict[str, Any] = {k: (None if v == "" else v) for k, v in meta.items()}
        return Chunk(
            chunk_id=chunk_id,
            document_id=str(cleaned_meta.get("document_id") or chunk_id),
            text=document,
            page_start=int(cleaned_meta.get("page_start") or 1),
            page_end=int(cleaned_meta.get("page_end") or 1),
            chunk_index=int(cleaned_meta.get("chunk_index") or 0),
            is_table=bool(cleaned_meta.get("is_table") or False),
            metadata={k: v for k, v in cleaned_meta.items() if k not in _RESERVED_KEYS},
        )

    # ---------------------- batch helpers ----------------------

    def all_chunks(self) -> list[Chunk]:
        """Renvoie tous les chunks indexés (utile pour rebuild BM25)."""
        rows = self._collection.get(include=["documents", "metadatas"])
        chunks: list[Chunk] = []
        for cid, doc, meta in zip(
            rows.get("ids", []),
            rows.get("documents", []),
            rows.get("metadatas", []),
            strict=False,
        ):
            chunks.append(self._row_to_chunk(cid, doc, meta or {}))
        return chunks


def load_chunks_from_jsonl(jsonl_path: Path) -> list[Chunk]:
    """Charge des chunks depuis un fichier JSONL (sortie du pipeline d'ingestion)."""
    chunks: list[Chunk] = []
    with jsonl_path.open(encoding="utf-8") as f:
        for line in f:
            data = json.loads(line)
            chunks.append(Chunk(**data))
    return chunks
