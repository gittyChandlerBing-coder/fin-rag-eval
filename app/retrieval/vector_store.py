import logging
from typing import Literal

from pydantic import BaseModel, ConfigDict
from tenacity import retry, stop_after_attempt, wait_exponential
from upstash_vector import Index, Vector
from upstash_vector.types import FusionAlgorithm, SparseVector, WeightingStrategy

from app.ingestion.schemas import DocumentChunk
from app.retrieval.embeddings import SparseEmbedding

logger = logging.getLogger(__name__)

SearchMode = Literal["dense", "sparse", "hybrid"]


class RetrievedChunk(BaseModel):
    """Represents a ranked search hit returned from the vector store."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    chunk_id: str
    source_filename: str
    page_number: int
    chunk_index: int
    text: str
    score: float


def _build_source_filter(source_filename: str) -> str:
    """Build a safe Upstash metadata filter expression for a source filename."""
    escaped = source_filename.replace("'", "\\'")
    return f"source_filename = '{escaped}'"


class UpstashVectorStore:
    """Manages idempotent upserts, cleanup, and hybrid RRF search on Upstash Vector."""

    def __init__(
        self,
        url: str,
        token: str,
        batch_size: int = 100,
    ) -> None:
        self._index = Index(url=url, token=token)
        self._batch_size = batch_size

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        reraise=True,
    )
    def delete_by_source(self, source_filename: str) -> int:
        """Remove all existing chunks for a filename to prevent stale ghost chunks."""
        result = self._index.delete(filter=_build_source_filter(source_filename))
        deleted = int(result.deleted)
        logger.info("Deleted %d existing chunks for %s", deleted, source_filename)
        return deleted

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        reraise=True,
    )
    def _upsert_batch(self, vectors: list[Vector]) -> None:
        self._index.upsert(vectors=vectors)

    def upsert_chunks(
        self,
        chunks: list[DocumentChunk],
        dense_vectors: list[list[float]],
        sparse_vectors: list[SparseEmbedding],
        *,
        replace_existing: bool = True,
    ) -> int:
        """Upsert document chunks with dense + sparse vectors in safe batches."""
        if not chunks:
            return 0

        if not (len(chunks) == len(dense_vectors) == len(sparse_vectors)):
            raise ValueError("chunks, dense_vectors, and sparse_vectors must have equal length")

        if replace_existing:
            for source_name in sorted({chunk.source_filename for chunk in chunks}):
                self.delete_by_source(source_name)

        records: list[Vector] = []
        for chunk, dense_vec, sparse_vec in zip(
            chunks, dense_vectors, sparse_vectors, strict=True
        ):
            upstash_sparse = (
                SparseVector(sparse_vec.indices, sparse_vec.values)
                if sparse_vec.indices
                else None
            )
            records.append(
                Vector(
                    id=chunk.chunk_id,
                    vector=dense_vec,
                    sparse_vector=upstash_sparse,
                    metadata={
                        "source_filename": chunk.source_filename,
                        "page_number": chunk.page_number,
                        "chunk_index": chunk.chunk_index,
                        "text": chunk.text,
                    },
                )
            )

        for i in range(0, len(records), self._batch_size):
            self._upsert_batch(records[i : i + self._batch_size])

        logger.info("Upserted %d chunks into Upstash Vector", len(records))
        return len(records)

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        reraise=True,
    )
    def search(
        self,
        *,
        dense_vector: list[float] | None = None,
        sparse_vector: SparseEmbedding | None = None,
        top_k: int = 5,
        mode: SearchMode = "hybrid",
        source_filename: str | None = None,
    ) -> list[RetrievedChunk]:
        """Run dense-only, sparse-only, or hybrid RRF search against Upstash Vector."""
        if top_k <= 0:
            raise ValueError("top_k must be greater than 0")

        has_sparse = bool(sparse_vector and sparse_vector.indices)
        filter_expr = _build_source_filter(source_filename) if source_filename else ""

        if mode == "dense":
            if dense_vector is None:
                raise ValueError("dense_vector is required for dense search")
            raw_hits = self._index.query(
                vector=dense_vector,
                top_k=top_k,
                include_metadata=True,
                filter=filter_expr,
            )
        elif mode == "sparse":
            if not has_sparse or sparse_vector is None:
                return []
            raw_hits = self._index.query(
                sparse_vector=SparseVector(sparse_vector.indices, sparse_vector.values),
                top_k=top_k,
                include_metadata=True,
                filter=filter_expr,
                weighting_strategy=WeightingStrategy.IDF,
            )
        else:
            if dense_vector is None:
                raise ValueError("dense_vector is required for hybrid search")
            if has_sparse and sparse_vector is not None:
                raw_hits = self._index.query(
                    vector=dense_vector,
                    sparse_vector=SparseVector(sparse_vector.indices, sparse_vector.values),
                    top_k=top_k,
                    include_metadata=True,
                    filter=filter_expr,
                    weighting_strategy=WeightingStrategy.IDF,
                    fusion_algorithm=FusionAlgorithm.RRF,
                )
            else:
                raw_hits = self._index.query(
                    vector=dense_vector,
                    top_k=top_k,
                    include_metadata=True,
                    filter=filter_expr,
                )

        results: list[RetrievedChunk] = []
        for hit in raw_hits:
            meta = hit.metadata or {}
            results.append(
                RetrievedChunk(
                    chunk_id=str(hit.id),
                    source_filename=str(meta.get("source_filename", "")),
                    page_number=int(meta.get("page_number", 0)),
                    chunk_index=int(meta.get("chunk_index", 0)),
                    text=str(meta.get("text", "")),
                    score=float(hit.score),
                )
            )
        return results

    def info(self) -> dict[str, int | str]:
        """Return index dimension and vector count for health checks."""
        stats = self._index.info()
        return {
            "dimension": int(stats.dimension),
            "vector_count": int(stats.vector_count),
            "similarity_function": str(stats.similarity_function),
        }
