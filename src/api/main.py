"""FastAPI app ESG_RAG."""

from __future__ import annotations

import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse

from src import __version__
from src.api.exceptions import register_exception_handlers
from src.api.routes import router
from src.config.logging import configure_logging, get_logger
from src.config.settings import settings

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    configure_logging()
    settings.ensure_dirs()
    logger.info(
        "api.startup",
        version=__version__,
        env=settings.env,
        llm_model=settings.llm_model,
        embedding_model=settings.embedding_model,
        vector_db=str(settings.vector_db_dir),
    )
    yield
    logger.info("api.shutdown")


def create_app() -> FastAPI:
    app = FastAPI(
        title="ESG_RAG API",
        version=__version__,
        description=(
            "API REST pour interroger un système RAG sur des rapports financiers "
            "et ESG, avec citations traçables et détection d'hallucinations."
        ),
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.api_cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def _log_requests(request: Request, call_next):  # type: ignore[no-untyped-def]
        start = time.perf_counter()
        response = await call_next(request)
        elapsed = (time.perf_counter() - start) * 1000
        logger.info(
            "api.request",
            method=request.method,
            path=request.url.path,
            status=response.status_code,
            duration_ms=round(elapsed, 1),
        )
        return response

    @app.get("/", include_in_schema=False)
    async def _root() -> RedirectResponse:
        return RedirectResponse(url="/docs")

    register_exception_handlers(app)
    app.include_router(router)
    return app


app = create_app()
