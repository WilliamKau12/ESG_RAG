"""Index BM25 (sparse) avec persistance disque.

Tokenizer simple FR/EN : minuscules, suppression de la ponctuation, filtrage
des tokens trop courts. Pas de stemming pour rester multilingue.
"""

from __future__ import annotations

import pickle
import re
from pathlib import Path
from typing import Any

from rank_bm25 import BM25Okapi

from src.config.logging import get_logger
from src.config.settings import settings
from src.ingestion.schemas import Chunk
from src.retrieval.exceptions import BM25Error
from src.retrieval.schemas import RetrievalMethod, RetrievedChunk

logger = get_logger(__name__)

_TOKEN_RE = re.compile(r"[A-Za-zÀ-ÿ0-9]{2,}", re.UNICODE)


def tokenize(text: str) -> list[str]:
    """Tokenizer minimaliste, multilingue, en minuscules."""
    return _TOKEN_RE.findall(text.lower())


class BM25Index:
    """Index BM25 in-memory avec persistance pickle.

    Stocke les chunks complets pour pouvoir restituer texte + metadata
    sans dépendre du vector store.
    """

    DEFAULT_FILENAME = "bm25.pkl"

    def __init__(self, persist_directory: Path | None | str = "default") -> None:
        if persist_directory == "default":
            self.persist_directory: Path | None = settings.vector_db_dir
        elif persist_directory is None:
            self.persist_directory = None
        else:
            self.persist_directory = Path(persist_directory)
        self._chunks: list[Chunk] = []
        self._tokenized: list[list[str]] = []
        self._bm25: BM25Okapi | None = None
        self._load_if_exists()

    @property
    def path(self) -> Path | None:
        if self.persist_directory is None:
            return None
        return self.persist_directory / self.DEFAULT_FILENAME

    # ---------------------- mutations ----------------------

    def build(self, chunks: list[Chunk]) -> None:
        """(Re)construit l'index depuis zéro."""
        self._chunks = list(chunks)
        self._tokenized = [tokenize(c.text) for c in self._chunks]
        self._rebuild_bm25()
        self._persist()
        logger.info("bm25.built", n_chunks=len(self._chunks))

    def add(self, chunks: list[Chunk]) -> None:
        """Ajoute des chunks et reconstruit l'index (BM25 ne supporte pas l'ajout incrémental)."""
        existing_ids = {c.chunk_id for c in self._chunks}
        new = [c for c in chunks if c.chunk_id not in existing_ids]
        if not new:
            return
        self._chunks.extend(new)
        self._tokenized.extend(tokenize(c.text) for c in new)
        self._rebuild_bm25()
        self._persist()

    def reset(self) -> None:
        self._chunks = []
        self._tokenized = []
        self._bm25 = None
        if self.path and self.path.exists():
            self.path.unlink()

    # ---------------------- recherche ----------------------

    def search(self, query: str, k: int = 10) -> list[RetrievedChunk]:
        if not self._chunks or self._bm25 is None:
            return []
        tokens = tokenize(query)
        if not tokens:
            return []
        scores = self._bm25.get_scores(tokens)
        # top-k indices triés
        ranked = sorted(enumerate(scores), key=lambda kv: kv[1], reverse=True)[:k]
        max_score = max(s for _, s in ranked) if ranked else 0.0
        results: list[RetrievedChunk] = []
        for rank, (idx, score) in enumerate(ranked):
            if score <= 0:
                continue
            normalized = float(score / max_score) if max_score > 0 else 0.0
            results.append(
                RetrievedChunk(
                    chunk=self._chunks[idx],
                    score=normalized,
                    rank=rank,
                    method=RetrievalMethod.SPARSE,
                    debug={"raw_bm25": float(score)},
                )
            )
        return results

    # ---------------------- io ----------------------

    def _rebuild_bm25(self) -> None:
        try:
            self._bm25 = BM25Okapi(self._tokenized) if self._tokenized else None
        except Exception as exc:
            raise BM25Error(f"Échec de construction BM25: {exc}") from exc

    def _persist(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "chunks": [c.model_dump() for c in self._chunks],
            "tokenized": self._tokenized,
        }
        with self.path.open("wb") as f:
            pickle.dump(payload, f)

    def _load_if_exists(self) -> None:
        if self.path is None or not self.path.exists():
            return
        try:
            with self.path.open("rb") as f:
                payload = pickle.load(f)
        except Exception as exc:
            logger.warning("bm25.load_failed", path=str(self.path), error=str(exc))
            return
        try:
            self._chunks = [Chunk(**d) for d in payload.get("chunks", [])]
            self._tokenized = list(payload.get("tokenized", []))
            self._rebuild_bm25()
            logger.info("bm25.loaded", path=str(self.path), n_chunks=len(self._chunks))
        except Exception as exc:
            logger.warning("bm25.deserialize_failed", error=str(exc))
            self._chunks = []
            self._tokenized = []
            self._bm25 = None

    def __len__(self) -> int:
        return len(self._chunks)
