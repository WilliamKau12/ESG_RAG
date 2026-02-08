"""Exceptions HTTP custom + handlers FastAPI."""

from __future__ import annotations

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse

from src.config.logging import get_logger
from src.evaluation.exceptions import EvaluationError
from src.generation.exceptions import GenerationError, LLMUnavailableError
from src.ingestion.exceptions import IngestionError
from src.retrieval.exceptions import RetrievalError

logger = get_logger(__name__)


class APIError(Exception):
    """Erreur métier remontée à l'utilisateur de l'API."""

    status_code: int = status.HTTP_400_BAD_REQUEST

    def __init__(self, detail: str, status_code: int | None = None) -> None:
        super().__init__(detail)
        self.detail = detail
        if status_code is not None:
            self.status_code = status_code


def _error_response(status_code: int, error: str, detail: str) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"error": error, "detail": detail},
    )


def register_exception_handlers(app: FastAPI) -> None:
    """Branche les handlers d'erreurs sur l'app FastAPI."""

    @app.exception_handler(APIError)
    async def _api_error(_: Request, exc: APIError) -> JSONResponse:
        logger.warning("api.error", code=exc.status_code, detail=exc.detail)
        return _error_response(exc.status_code, exc.__class__.__name__, exc.detail)

    @app.exception_handler(IngestionError)
    async def _ingestion_error(_: Request, exc: IngestionError) -> JSONResponse:
        logger.warning("api.ingestion_error", detail=str(exc))
        return _error_response(
            status.HTTP_422_UNPROCESSABLE_ENTITY, "IngestionError", str(exc)
        )

    @app.exception_handler(RetrievalError)
    async def _retrieval_error(_: Request, exc: RetrievalError) -> JSONResponse:
        logger.warning("api.retrieval_error", detail=str(exc))
        return _error_response(
            status.HTTP_503_SERVICE_UNAVAILABLE, "RetrievalError", str(exc)
        )

    @app.exception_handler(LLMUnavailableError)
    async def _llm_unavailable(_: Request, exc: LLMUnavailableError) -> JSONResponse:
        logger.error("api.llm_unavailable", detail=str(exc))
        return _error_response(
            status.HTTP_503_SERVICE_UNAVAILABLE, "LLMUnavailableError", str(exc)
        )

    @app.exception_handler(GenerationError)
    async def _generation_error(_: Request, exc: GenerationError) -> JSONResponse:
        logger.warning("api.generation_error", detail=str(exc))
        return _error_response(
            status.HTTP_500_INTERNAL_SERVER_ERROR, "GenerationError", str(exc)
        )

    @app.exception_handler(EvaluationError)
    async def _evaluation_error(_: Request, exc: EvaluationError) -> JSONResponse:
        logger.warning("api.evaluation_error", detail=str(exc))
        return _error_response(
            status.HTTP_500_INTERNAL_SERVER_ERROR, "EvaluationError", str(exc)
        )
