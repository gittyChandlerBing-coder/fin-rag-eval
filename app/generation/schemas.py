from pydantic import BaseModel, ConfigDict, Field

from app.retrieval.vector_store import SearchMode


class Citation(BaseModel):
    """A verified source reference linked to an inline [index] marker in the answer."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    index: int = Field(ge=1)
    chunk_id: str = Field(min_length=1)
    source_filename: str = Field(min_length=1)
    page_number: int = Field(ge=1)
    score: float
    snippet: str = Field(min_length=1)


class GenerationResult(BaseModel):
    """Structured output returned by the grounded LLM generator."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    answer: str = Field(min_length=1)
    citations: list[Citation] = Field(default_factory=list)
    grounded: bool
    model_used: str = Field(min_length=1)
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)


class IngestionSummary(BaseModel):
    """Metrics returned after parsing, chunking, embedding, and indexing a PDF."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source_filename: str = Field(min_length=1)
    pages_parsed: int = Field(ge=1)
    chunks_indexed: int = Field(ge=1)
    latency_ms: float = Field(ge=0.0)


class QueryResponse(BaseModel):
    """End-to-end RAG response returned to API clients and the frontend."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    question: str = Field(min_length=1)
    answer: str = Field(min_length=1)
    citations: list[Citation] = Field(default_factory=list)
    grounded: bool
    mode: SearchMode
    model_used: str = Field(min_length=1)
    cache_hit: bool
    latency_ms: float = Field(ge=0.0)
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
