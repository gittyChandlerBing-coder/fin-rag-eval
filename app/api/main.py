import logging
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, File, HTTPException, Query, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field

from app.core.config import get_settings
from app.generation.pipeline import RAGPipeline
from app.generation.schemas import IngestionSummary, QueryResponse
from app.retrieval.vector_store import SearchMode

logger = logging.getLogger(__name__)

MAX_PDF_BYTES = 25 * 1024 * 1024  # 25 MB upload guard


class QueryRequest(BaseModel):
    """Incoming payload for POST /query."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=20)
    mode: SearchMode = "hybrid"
    source_filename: str | None = Field(default=None, min_length=1)
    use_cache: bool = True


class HealthResponse(BaseModel):
    """Health check payload reporting API, vector index, and Redis status."""

    status: str
    app_env: str
    vector_store: dict[str, int | str]
    redis_connected: bool


@lru_cache(maxsize=1)
def get_pipeline() -> RAGPipeline:
    """Create and reuse a single RAGPipeline instance across requests."""
    return RAGPipeline.from_settings(get_settings())


PipelineDep = Annotated[RAGPipeline, Depends(get_pipeline)]

app = FastAPI(
    title="Fin-RAG-Eval API",
    description="Hybrid RAG pipeline for financial reports with verified citations.",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse, tags=["system"])
def health_check(pipeline: PipelineDep) -> HealthResponse:
    """Verify API readiness along with Upstash Vector and Redis connectivity."""
    settings = get_settings()
    try:
        deps = pipeline.health()
    except Exception as exc:
        logger.exception("Health check dependency failure")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Vector store unavailable: {exc}",
        ) from exc

    return HealthResponse(
        status="ok",
        app_env=settings.app_env,
        vector_store=deps["vector_store"],  # type: ignore[arg-type]
        redis_connected=bool(deps["redis_connected"]),
    )


@app.post("/ingest", response_model=IngestionSummary, tags=["rag"])
async def ingest_document(
    file: Annotated[UploadFile, File(...)],
    pipeline: PipelineDep,
    replace_existing: Annotated[bool, Query()] = True,
) -> IngestionSummary:
    """Upload a financial PDF, parse tables, chunk deterministically, and index vectors."""
    raw_name = file.filename or ""
    safe_name = Path(raw_name).name
    if not safe_name.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only .pdf files are supported.",
        )

    content = await file.read()
    if not content:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded PDF file is empty.",
        )
    if len(content) > MAX_PDF_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail="File exceeds the 25 MB upload limit.",
        )

    with tempfile.TemporaryDirectory() as tmp_dir:
        temp_pdf = Path(tmp_dir) / safe_name
        temp_pdf.write_bytes(content)
        try:
            return pipeline.ingest_pdf(temp_pdf, replace_existing=replace_existing)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc


@app.post("/query", response_model=QueryResponse, tags=["rag"])
def query_documents(
    payload: QueryRequest,
    pipeline: PipelineDep,
) -> QueryResponse:
    """Run hybrid retrieval and return a grounded answer with verified inline citations."""
    try:
        return pipeline.query(
            payload.question,
            top_k=payload.top_k,
            mode=payload.mode,
            source_filename=payload.source_filename,
            use_cache=payload.use_cache,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
