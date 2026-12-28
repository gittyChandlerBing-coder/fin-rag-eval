from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.api import main
from app.api.main import app, get_pipeline
from app.generation.schemas import Citation, IngestionSummary, QueryResponse


class FakePipeline:
    """In-memory stand-in for RAGPipeline used to test FastAPI routes offline."""

    def __init__(self) -> None:
        self.last_ingested_name: str | None = None
        self.last_query_kwargs: dict[str, object] = {}

    def health(self) -> dict[str, object]:
        return {
            "vector_store": {
                "dimension": 768,
                "vector_count": 49,
                "similarity_function": "COSINE",
            },
            "redis_connected": True,
        }

    def ingest_pdf(
        self,
        file_path: Path | str,
        *,
        replace_existing: bool = True,
    ) -> IngestionSummary:
        self.last_ingested_name = Path(file_path).name
        return IngestionSummary(
            source_filename=self.last_ingested_name,
            pages_parsed=23,
            chunks_indexed=49,
            latency_ms=145.2,
        )

    def query(
        self,
        question: str,
        *,
        top_k: int | None = None,
        mode: str = "hybrid",
        source_filename: str | None = None,
        use_cache: bool = True,
    ) -> QueryResponse:
        self.last_query_kwargs = {
            "question": question,
            "top_k": top_k,
            "mode": mode,
            "source_filename": source_filename,
            "use_cache": use_cache,
        }
        return QueryResponse(
            question=question,
            answer="TCS Q3 FY26 revenue was 670,870 Mn [1].",
            citations=[
                Citation(
                    index=1,
                    chunk_id="chunk-1",
                    source_filename="tcs_q3.pdf",
                    page_number=3,
                    score=0.95,
                    snippet="INR Revenue of 670,870 Mn.",
                )
            ],
            grounded=True,
            mode=mode,  # type: ignore[arg-type]
            model_used="openai/gpt-oss-20b",
            cache_hit=False,
            latency_ms=210.4,
            prompt_tokens=180,
            completion_tokens=22,
        )


@pytest.fixture
def fake_pipeline() -> FakePipeline:
    return FakePipeline()


@pytest.fixture
def client(fake_pipeline: FakePipeline) -> Iterator[TestClient]:
    app.dependency_overrides[get_pipeline] = lambda: fake_pipeline
    try:
        yield TestClient(app)
    finally:
        app.dependency_overrides.clear()


def test_health_endpoint_returns_ok(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        main,
        "get_settings",
        lambda: SimpleNamespace(app_env="test"),
    )

    resp = client.get("/health")

    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["app_env"] == "test"
    assert body["redis_connected"] is True
    assert body["vector_store"]["vector_count"] == 49


def test_query_endpoint_returns_grounded_response(
    client: TestClient,
    fake_pipeline: FakePipeline,
) -> None:
    resp = client.post(
        "/query",
        json={
            "question": "What was TCS Q3 FY26 revenue?",
            "top_k": 3,
            "mode": "hybrid",
            "use_cache": False,
        },
    )

    assert resp.status_code == 200
    body = resp.json()
    assert body["grounded"] is True
    assert body["citations"][0]["page_number"] == 3
    assert fake_pipeline.last_query_kwargs["top_k"] == 3
    assert fake_pipeline.last_query_kwargs["use_cache"] is False


def test_query_endpoint_rejects_invalid_payload(client: TestClient) -> None:
    resp = client.post("/query", json={"question": "", "extra_field": 123})
    assert resp.status_code == 422


def test_ingest_endpoint_accepts_pdf_and_preserves_filename(
    client: TestClient,
    fake_pipeline: FakePipeline,
) -> None:
    resp = client.post(
        "/ingest",
        files={"file": ("tcs_q3.pdf", b"%PDF-1.4 fake content", "application/pdf")},
    )

    assert resp.status_code == 200
    body = resp.json()
    assert body["source_filename"] == "tcs_q3.pdf"
    assert body["chunks_indexed"] == 49
    assert fake_pipeline.last_ingested_name == "tcs_q3.pdf"


def test_ingest_endpoint_rejects_non_pdf_and_empty_uploads(
    client: TestClient,
) -> None:
    non_pdf = client.post(
        "/ingest",
        files={"file": ("notes.txt", b"hello", "text/plain")},
    )
    assert non_pdf.status_code == 400

    empty_pdf = client.post(
        "/ingest",
        files={"file": ("empty.pdf", b"", "application/pdf")},
    )
    assert empty_pdf.status_code == 400
