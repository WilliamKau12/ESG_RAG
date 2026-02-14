"""Client HTTP pour parler à l'API ESG_RAG depuis l'UI Streamlit.

Configurable via la variable d'environnement ``RAG_API_URL`` (défaut
``http://localhost:8000``). Toutes les méthodes lèvent ``APIClientError`` en cas
d'erreur HTTP, avec le détail renvoyé par le backend.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx


class APIClientError(Exception):
    """Erreur côté client API (HTTP non 2xx ou problème réseau)."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


def _default_base_url() -> str:
    return os.environ.get("RAG_API_URL", "http://localhost:8000")


class APIClient:
    """Wrapper minimal autour de l'API."""

    def __init__(
        self,
        base_url: str | None = None,
        timeout: float = 120.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.base_url = (base_url or _default_base_url()).rstrip("/")
        self.timeout = timeout
        self._client = client or httpx.Client(base_url=self.base_url, timeout=timeout)

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> APIClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    # ----------------- helpers -----------------

    def _get(self, path: str, **kwargs: Any) -> dict[str, Any]:
        try:
            r = self._client.get(path, **kwargs)
        except httpx.HTTPError as exc:
            raise APIClientError(f"Erreur réseau GET {path} : {exc}") from exc
        return self._handle(r)

    def _post(self, path: str, **kwargs: Any) -> dict[str, Any]:
        try:
            r = self._client.post(path, **kwargs)
        except httpx.HTTPError as exc:
            raise APIClientError(f"Erreur réseau POST {path} : {exc}") from exc
        return self._handle(r)

    def _delete(self, path: str, **kwargs: Any) -> dict[str, Any]:
        try:
            r = self._client.delete(path, **kwargs)
        except httpx.HTTPError as exc:
            raise APIClientError(f"Erreur réseau DELETE {path} : {exc}") from exc
        return self._handle(r)

    @staticmethod
    def _handle(response: httpx.Response) -> dict[str, Any]:
        if response.status_code >= 400:
            try:
                payload = response.json()
                detail = payload.get("detail") or payload.get("error") or response.text
            except Exception:
                detail = response.text
            raise APIClientError(
                f"HTTP {response.status_code} : {detail}", status_code=response.status_code
            )
        if not response.content:
            return {}
        return response.json()

    # ----------------- endpoints -----------------

    def health(self) -> dict[str, Any]:
        return self._get("/health")

    def stats(self) -> dict[str, Any]:
        return self._get("/stats")

    def list_documents(self) -> dict[str, Any]:
        return self._get("/documents")

    def delete_document(self, document_id: str) -> dict[str, Any]:
        return self._delete(f"/documents/{document_id}")

    def query(
        self,
        question: str,
        *,
        top_k: int = 5,
        use_rerank: bool = True,
        use_evaluation: bool = True,
        use_self_consistency: bool = False,
        filters: dict[str, Any] | None = None,
        domain: str = "general",
    ) -> dict[str, Any]:
        payload = {
            "question": question,
            "top_k": top_k,
            "use_rerank": use_rerank,
            "use_evaluation": use_evaluation,
            "use_self_consistency": use_self_consistency,
            "filters": filters or {},
            "domain": domain,
        }
        return self._post("/query", json=payload)

    def query_stream(
        self,
        question: str,
        *,
        top_k: int = 5,
        use_rerank: bool = True,
        use_evaluation: bool = True,
        filters: dict[str, Any] | None = None,
        domain: str = "general",
    ) -> Iterator[dict[str, Any]]:
        """Stream SSE : yield des dicts ``{"event": "token"|"done"|"error", "data": ...}``."""
        payload = {
            "question": question,
            "top_k": top_k,
            "use_rerank": use_rerank,
            "use_evaluation": use_evaluation,
            "use_self_consistency": False,
            "filters": filters or {},
            "domain": domain,
        }
        try:
            with self._client.stream("POST", "/query/stream", json=payload) as r:
                if r.status_code >= 400:
                    raise APIClientError(
                        f"HTTP {r.status_code}", status_code=r.status_code
                    )
                event = "message"
                data_lines: list[str] = []
                for line in r.iter_lines():
                    if line == "":
                        if data_lines:
                            data = "\n".join(data_lines)
                            if event == "done":
                                try:
                                    data = json.loads(data)
                                except json.JSONDecodeError:
                                    pass
                            yield {"event": event, "data": data}
                        event = "message"
                        data_lines = []
                        continue
                    if line.startswith("event:"):
                        event = line.split(":", 1)[1].strip()
                    elif line.startswith("data:"):
                        data_lines.append(line.split(":", 1)[1].lstrip())
        except httpx.HTTPError as exc:
            raise APIClientError(f"Erreur réseau stream : {exc}") from exc

    def ingest(self, pdf_path: Path | str) -> dict[str, Any]:
        path = Path(pdf_path)
        if not path.exists():
            raise APIClientError(f"Fichier introuvable : {path}")
        with path.open("rb") as f:
            files = {"file": (path.name, f, "application/pdf")}
            return self._post("/ingest", files=files)

    def ingest_bytes(self, filename: str, content: bytes) -> dict[str, Any]:
        files = {"file": (filename, content, "application/pdf")}
        return self._post("/ingest", files=files)
