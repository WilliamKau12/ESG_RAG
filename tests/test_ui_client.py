"""Tests de l'APIClient via httpx.MockTransport (pas de réseau)."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from src.ui.api_client import APIClient, APIClientError


def _make_client(handler) -> APIClient:  # type: ignore[no-untyped-def]
    transport = httpx.MockTransport(handler)
    httpx_client = httpx.Client(
        transport=transport, base_url="http://test", timeout=10.0
    )
    return APIClient(base_url="http://test", client=httpx_client)


# ============================== Endpoints simples ==============================


def test_health() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        assert req.method == "GET" and req.url.path == "/health"
        return httpx.Response(
            200,
            json={"status": "ok", "n_chunks_indexed": 42, "n_documents": 3, "components": {}},
        )

    with _make_client(handler) as c:
        body = c.health()
    assert body["status"] == "ok"
    assert body["n_chunks_indexed"] == 42


def test_list_documents() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        assert req.url.path == "/documents"
        return httpx.Response(
            200,
            json={
                "n_documents": 1,
                "n_chunks_total": 3,
                "documents": [
                    {
                        "document_id": "abc",
                        "n_chunks": 3,
                        "company": "TotalAcme",
                        "fiscal_year": 2023,
                    }
                ],
            },
        )

    with _make_client(handler) as c:
        res = c.list_documents()
    assert res["n_documents"] == 1


def test_stats() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"n_chunks": 12, "languages": {"fr": 12}})

    with _make_client(handler) as c:
        s = c.stats()
    assert s["n_chunks"] == 12


# ============================== /query ==============================


def test_query_sends_correct_payload() -> None:
    captured: dict = {}

    def handler(req: httpx.Request) -> httpx.Response:
        assert req.method == "POST"
        assert req.url.path == "/query"
        captured.update(json.loads(req.content))
        return httpx.Response(
            200,
            json={
                "question": "Q?",
                "answer": "A [Source: x.pdf, p.1]",
                "answer_raw": "A [1]",
                "citations": [{"citation_id": 1, "chunk_id": "c", "document_id": "d",
                               "source_path": "/x.pdf", "page_start": 1, "page_end": 1, "snippet": "x"}],
                "no_answer": False,
                "domain": "esg",
                "confidence": 0.85,
                "hallucination_score": 0.15,
                "hallucination_report": {"decision": "accept"},
                "metadata": {},
            },
        )

    with _make_client(handler) as c:
        res = c.query("Q?", top_k=5, filters={"company": "Acme"}, domain="esg")
    assert captured["question"] == "Q?"
    assert captured["top_k"] == 5
    assert captured["filters"] == {"company": "Acme"}
    assert captured["domain"] == "esg"
    assert res["confidence"] == 0.85


def test_query_propagates_4xx_as_error() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(409, json={"detail": "base vide"})

    with _make_client(handler) as c, pytest.raises(APIClientError) as exc_info:
        c.query("Q?")
    assert exc_info.value.status_code == 409
    assert "base vide" in str(exc_info.value)


def test_handle_non_json_error() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="oops")

    with _make_client(handler) as c, pytest.raises(APIClientError) as exc_info:
        c.health()
    assert exc_info.value.status_code == 500
    assert "oops" in str(exc_info.value)


def test_network_error_wrapped() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("nope")

    with _make_client(handler) as c, pytest.raises(APIClientError):
        c.health()


# ============================== /ingest ==============================


def test_ingest_sends_multipart(tmp_path: Path) -> None:
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.4 fake")

    captured: dict = {}

    def handler(req: httpx.Request) -> httpx.Response:
        assert req.method == "POST" and req.url.path == "/ingest"
        captured["content_type"] = req.headers.get("content-type", "")
        captured["body_size"] = len(req.content)
        return httpx.Response(
            201,
            json={
                "filename": "doc.pdf",
                "document_id": "abc",
                "n_chunks": 5,
                "n_indexed": 5,
                "metadata": {"source_path": str(pdf), "file_hash": "h", "n_pages": 1},
            },
        )

    with _make_client(handler) as c:
        res = c.ingest(pdf)
    assert "multipart/form-data" in captured["content_type"]
    assert res["filename"] == "doc.pdf"
    assert res["n_chunks"] == 5


def test_ingest_missing_file(tmp_path: Path) -> None:
    with _make_client(lambda r: httpx.Response(200, json={})) as c:
        with pytest.raises(APIClientError):
            c.ingest(tmp_path / "missing.pdf")


def test_ingest_bytes() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(201, json={"filename": "x.pdf", "document_id": "h", "n_chunks": 1, "n_indexed": 1, "metadata": {"source_path": "x", "file_hash": "h", "n_pages": 1}})

    with _make_client(handler) as c:
        res = c.ingest_bytes("x.pdf", b"%PDF-1.4 ...")
    assert res["filename"] == "x.pdf"


# ============================== /documents/{id} ==============================


def test_delete_document_ok() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        assert req.method == "DELETE"
        assert req.url.path == "/documents/abc"
        return httpx.Response(200, json={"document_id": "abc", "n_chunks_deleted": 3})

    with _make_client(handler) as c:
        res = c.delete_document("abc")
    assert res["n_chunks_deleted"] == 3


def test_delete_document_404() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"detail": "introuvable"})

    with _make_client(handler) as c, pytest.raises(APIClientError) as exc_info:
        c.delete_document("nope")
    assert exc_info.value.status_code == 404


# ============================== /query/stream (SSE) ==============================


def test_query_stream_parses_events() -> None:
    sse_body = (
        "event: token\ndata: Le \n"
        "\n"
        "event: token\ndata: Scope 1 [1].\n"
        "\n"
        "event: done\ndata: " + json.dumps({"answer": "Le Scope 1 [1].", "citations": []}) + "\n"
        "\n"
    )

    def handler(req: httpx.Request) -> httpx.Response:
        assert req.method == "POST" and req.url.path == "/query/stream"
        return httpx.Response(
            200,
            content=sse_body,
            headers={"content-type": "text/event-stream"},
        )

    with _make_client(handler) as c:
        events = list(c.query_stream("Q?", top_k=2))

    types = [e["event"] for e in events]
    assert types == ["token", "token", "done"]
    assert events[-1]["data"]["answer"] == "Le Scope 1 [1]."
