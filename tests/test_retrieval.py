import math
from types import SimpleNamespace

import pytest
from upstash_vector.types import FusionAlgorithm, WeightingStrategy

from app.ingestion.schemas import DocumentChunk
from app.retrieval import embeddings, vector_store
from app.retrieval.embeddings import GeminiEmbedder, SparseEmbedding, encode_sparse_bm25
from app.retrieval.vector_store import UpstashVectorStore


class FakeIndex:
    """In-memory mock of Upstash Vector Index for fast, offline unit tests."""

    def __init__(self) -> None:
        self.deleted_filters: list[str] = []
        self.upsert_batches: list[list[object]] = []
        self.last_query_kwargs: dict[str, object] = {}

    def delete(self, **kwargs: str) -> SimpleNamespace:
        self.deleted_filters.append(kwargs["filter"])
        return SimpleNamespace(deleted=2)

    def upsert(self, *, vectors: list[object]) -> None:
        self.upsert_batches.append(list(vectors))

    def query(self, **kwargs: object) -> list[SimpleNamespace]:
        self.last_query_kwargs = kwargs
        return [
            SimpleNamespace(
                id="chunk-uuid-1",
                score=0.91,
                metadata={
                    "source_filename": "tcs_q3.pdf",
                    "page_number": 4,
                    "chunk_index": 0,
                    "text": "Revenue grew 6.1% YoY.",
                },
            )
        ]


def test_encode_sparse_bm25_query_and_document_saturation() -> None:
    query_vec = encode_sparse_bm25("the Q3 FY26 EBITDA", is_query=True)

    assert len(query_vec.indices) == 3
    assert all(val == 1.0 for val in query_vec.values)
    assert all(0 <= idx <= 0x7FFFFFFF for idx in query_vec.indices)

    doc_once = encode_sparse_bm25("revenue")
    doc_five = encode_sparse_bm25("revenue " * 5)

    assert doc_five.indices == doc_once.indices
    assert doc_five.values[0] > doc_once.values[0]
    assert doc_five.values[0] < doc_once.values[0] * 5


def test_encode_sparse_bm25_empty_and_stopwords_only() -> None:
    empty_vec = encode_sparse_bm25("the and of in")

    assert empty_vec.indices == []
    assert empty_vec.values == []


def test_gemini_embedder_batches_and_normalizes(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[list[str], str]] = []

    class FakeModels:
        def embed_content(self, *, model: str, contents: list[str], config: object) -> object:
            calls.append((list(contents), str(getattr(config, "task_type", ""))))
            fake_embs = [SimpleNamespace(values=[3.0, 4.0]) for _ in contents]
            return SimpleNamespace(embeddings=fake_embs)

    class FakeClient:
        def __init__(self, api_key: str) -> None:
            assert api_key == "test-key"
            self.models = FakeModels()

    monkeypatch.setattr(embeddings.genai, "Client", FakeClient)

    embedder = GeminiEmbedder(api_key="test-key", output_dim=2, batch_size=2)
    vectors = embedder.embed_documents(["chunk 1", "chunk 2", "chunk 3"])

    assert len(calls) == 2
    assert calls[0] == (["chunk 1", "chunk 2"], "RETRIEVAL_DOCUMENT")
    assert calls[1] == (["chunk 3"], "RETRIEVAL_DOCUMENT")
    assert len(vectors) == 3
    for vec in vectors:
        assert math.sqrt(sum(v * v for v in vec)) == pytest.approx(1.0)
        assert vec == pytest.approx([0.6, 0.8])


def test_gemini_embedder_blank_query_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(embeddings.genai, "Client", lambda api_key: SimpleNamespace())
    embedder = GeminiEmbedder(api_key="test-key")

    with pytest.raises(ValueError, match="Query cannot be empty"):
        embedder.embed_query("   ")


def test_upsert_chunks_deletes_old_source_and_batches(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_index = FakeIndex()
    monkeypatch.setattr(vector_store, "Index", lambda url, token: fake_index)

    store = UpstashVectorStore(url="https://test.upstash.io", token="tok", batch_size=2)
    chunks = [
        DocumentChunk(
            chunk_id=f"id-{i}",
            source_filename="tcs_q3.pdf",
            page_number=1,
            chunk_index=i,
            text=f"Financial metric {i}",
        )
        for i in range(3)
    ]
    dense_vecs = [[0.1, 0.2] for _ in range(3)]
    sparse_vecs = [SparseEmbedding(indices=[10], values=[1.5]) for _ in range(3)]

    count = store.upsert_chunks(chunks, dense_vecs, sparse_vecs, replace_existing=True)

    assert count == 3
    assert fake_index.deleted_filters == ["source_filename = 'tcs_q3.pdf'"]
    assert len(fake_index.upsert_batches) == 2
    assert len(fake_index.upsert_batches[0]) == 2
    assert len(fake_index.upsert_batches[1]) == 1


def test_search_hybrid_uses_rrf_and_maps_results(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_index = FakeIndex()
    monkeypatch.setattr(vector_store, "Index", lambda url, token: fake_index)

    store = UpstashVectorStore(url="https://test.upstash.io", token="tok")
    hits = store.search(
        dense_vector=[0.1, 0.2],
        sparse_vector=SparseEmbedding(indices=[10], values=[1.0]),
        top_k=3,
        mode="hybrid",
        source_filename="tcs_q3.pdf",
    )

    assert len(hits) == 1
    assert hits[0].chunk_id == "chunk-uuid-1"
    assert hits[0].page_number == 4
    assert hits[0].score == pytest.approx(0.91)
    assert fake_index.last_query_kwargs["fusion_algorithm"] == FusionAlgorithm.RRF
    assert fake_index.last_query_kwargs["weighting_strategy"] == WeightingStrategy.IDF
    assert fake_index.last_query_kwargs["filter"] == "source_filename = 'tcs_q3.pdf'"
