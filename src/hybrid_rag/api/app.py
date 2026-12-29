"""HTTP API. Run with `uvicorn hybrid_rag.api.app:create_app --factory`.

There is no authentication: expose it on a trusted network only. Requests sent by other web
sites and unknown host names are refused, since a browser can reach a server on localhost.
"""

import logging
import shutil
import tempfile
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import FastAPI, Request, UploadFile
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from hybrid_rag.chunking.strategies import Strategy
from hybrid_rag.generation.pipeline import AnswerResult
from hybrid_rag.ingestion.loaders import SUPPORTED_SUFFIXES, load_file
from hybrid_rag.ingestion.markdown import LoadError
from hybrid_rag.llm.client import LLMError
from hybrid_rag.retrieval.retriever import Mode, Trace
from hybrid_rag.service import ConfigurationError, RagService

logger = logging.getLogger(__name__)
MAX_UPLOAD_BYTES = 10 * 1024 * 1024


class Query(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    mode: Mode = "hybrid"
    rerank: bool = True
    strategy: Strategy | None = None


class DocumentInfo(BaseModel):
    doc_id: str
    title: str
    characters: int
    sections: int


class IngestSummary(BaseModel):
    strategy: Strategy
    documents: int
    chunks: int
    duplicates: int


def _save_uploads(service: RagService, files: list[UploadFile]) -> None:
    """Validate every file before keeping any of them."""
    with tempfile.TemporaryDirectory() as staging:
        staged = []
        for file in files:
            # Keep the base name only, whatever path the client sent.
            name = Path((file.filename or "").replace("\\", "/")).name
            content = file.file.read(MAX_UPLOAD_BYTES + 1)
            if Path(name).suffix.lower() not in SUPPORTED_SUFFIXES:
                raise LoadError(f"Unsupported format or missing name: {name!r}")
            if len(content) > MAX_UPLOAD_BYTES:
                raise LoadError(f"File over {MAX_UPLOAD_BYTES} bytes: {name}")
            path = Path(staging) / name
            path.write_bytes(content)
            load_file(path, root=Path(staging))
            staged.append(path)
        service.uploads_dir.mkdir(parents=True, exist_ok=True)
        for path in staged:
            shutil.copy(path, service.uploads_dir / path.name)


def create_app(service: RagService | None = None) -> FastAPI:
    service = service or RagService()
    app = FastAPI(
        title="Hybrid RAG with verified citations",
        version="0.1.0",
        description="Dense + BM25 retrieval, reranking, grounded answers, checked citations.",
    )

    @app.middleware("http")
    async def refuse_other_sites(request: Request, call_next):
        # Browsers name the page that sends a write; scripts and the interface send no Origin.
        origin = request.headers.get("origin")
        if (
            request.method not in ("GET", "HEAD", "OPTIONS")
            and origin is not None
            and urlsplit(origin).netloc != request.headers.get("host")
        ):
            return JSONResponse({"detail": "Cross-site request refused."}, status_code=403)
        return await call_next(request)

    hosts = [h.strip() for h in service.settings.allowed_hosts.split(",") if h.strip()]
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=hosts)

    def handler(status: int):
        def respond(_: Request, error: Exception) -> JSONResponse:
            logger.warning("%s: %s", type(error).__name__, error)
            return JSONResponse({"detail": str(error)}, status_code=status)

        return respond

    for error, status in (
        (FileNotFoundError, 409),
        (LoadError, 422),
        (ConfigurationError, 503),
        (LLMError, 502),
    ):
        app.add_exception_handler(error, handler(status))

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/v1/ask")
    def ask(query: Query) -> AnswerResult:
        """Answer with verified inline citations, or say that the corpus does not know."""
        with service.lock:
            pipeline = service.pipeline(query.strategy)
            return pipeline.ask(query.question, mode=query.mode, rerank=query.rerank)

    @app.post("/v1/search")
    def search(query: Query) -> Trace:
        """Retrieval only, with scores and ranks at every stage. Needs no LLM."""
        with service.lock:
            retriever = service.retriever(query.strategy)
            return retriever.retrieve(query.question, mode=query.mode, rerank=query.rerank)

    @app.get("/v1/documents")
    def documents() -> list[DocumentInfo]:
        return [
            DocumentInfo(
                doc_id=d.doc_id, title=d.title, characters=len(d.text), sections=len(d.sections)
            )
            for d in service.load_documents()
        ]

    @app.post("/v1/ingest")
    def ingest(
        files: list[UploadFile] | None = None, strategy: Strategy | None = None
    ) -> IngestSummary:
        """Add optional files (md, txt, html, pdf), then rebuild the indexes."""
        with service.lock:
            if files:
                _save_uploads(service, files)
            return IngestSummary(**service.ingest(strategy or service.settings.chunking_strategy))

    return app
