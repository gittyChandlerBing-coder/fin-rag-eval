import logging
import time
from pathlib import Path

from app.core.cache import RedisQueryCache
from app.core.config import Settings
from app.generation.llm import GroqGenerator
from app.generation.schemas import IngestionSummary, QueryResponse
from app.ingestion.chunker import chunk_pages
from app.ingestion.parser import parse_pdf
from app.retrieval.embeddings import GeminiEmbedder, encode_sparse_bm25
from app.retrieval.vector_store import SearchMode, UpstashVectorStore

logger = logging.getLogger(__name__)


class RAGPipeline:
    """End-to-end orchestrator wiring ingestion, hybrid retrieval, caching, and generation."""

    def __init__(
        self,
        *,
        embedder: GeminiEmbedder,
        vector_store: UpstashVectorStore,
        generator: GroqGenerator,
        cache: RedisQueryCache | None = None,
        chunk_size: int = 500,
        chunk_overlap: int = 75,
        default_top_k: int = 5,
    ) -> None:
        self._embedder = embedder
        self._vector_store = vector_store
        self._generator = generator
        self._cache = cache
        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap
        self._default_top_k = default_top_k

    @classmethod
    def from_settings(cls, settings: Settings) -> "RAGPipeline":
        """Build a fully configured RAGPipeline from validated application Settings."""
        embedder = GeminiEmbedder(api_key=settings.gemini_api_key.get_secret_value())
        vector_store = UpstashVectorStore(
            url=settings.upstash_vector_rest_url,
            token=settings.upstash_vector_rest_token.get_secret_value(),
        )
        generator = GroqGenerator(api_key=settings.groq_api_key.get_secret_value())
        cache = RedisQueryCache(
            url=settings.upstash_redis_rest_url,
            token=settings.upstash_redis_rest_token.get_secret_value(),
        )
        return cls(
            embedder=embedder,
            vector_store=vector_store,
            generator=generator,
            cache=cache,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            default_top_k=settings.top_k_retrieval,
        )

    def ingest_pdf(
        self,
        file_path: Path | str,
        *,
        replace_existing: bool = True,
    ) -> IngestionSummary:
        """Parse a PDF, chunk deterministically, index dense+sparse vectors, and bust cache."""
        start = time.perf_counter()
        pages = parse_pdf(file_path)
        chunks = chunk_pages(
            pages,
            chunk_size=self._chunk_size,
            chunk_overlap=self._chunk_overlap,
        )

        dense_vectors = self._embedder.embed_documents([c.text for c in chunks])
        sparse_vectors = [encode_sparse_bm25(c.text) for c in chunks]
        indexed_count = self._vector_store.upsert_chunks(
            chunks,
            dense_vectors,
            sparse_vectors,
            replace_existing=replace_existing,
        )

        if self._cache is not None:
            self._cache.bump_version()

        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        summary = IngestionSummary(
            source_filename=pages[0].source_filename,
            pages_parsed=len(pages),
            chunks_indexed=indexed_count,
            latency_ms=latency_ms,
        )
        logger.info("Ingested %s: %s", summary.source_filename, summary.model_dump())
        return summary

    def query(
        self,
        question: str,
        *,
        top_k: int | None = None,
        mode: SearchMode = "hybrid",
        source_filename: str | None = None,
        use_cache: bool = True,
    ) -> QueryResponse:
        """Answer a financial question using Redis cache, hybrid retrieval, and Groq LLM."""
        cleaned = question.strip()
        if not cleaned:
            raise ValueError("Question cannot be empty")

        effective_top_k = top_k if top_k is not None else self._default_top_k
        start = time.perf_counter()

        if use_cache and self._cache is not None:
            cached = self._cache.get(
                question=cleaned,
                mode=mode,
                top_k=effective_top_k,
                source_filename=source_filename,
            )
            if cached is not None:
                latency_ms = round((time.perf_counter() - start) * 1000, 2)
                logger.info("Cache HIT for query in %.2f ms", latency_ms)
                return QueryResponse(
                    question=cleaned,
                    answer=cached.answer,
                    citations=cached.citations,
                    grounded=cached.grounded,
                    mode=mode,
                    model_used=cached.model_used,
                    cache_hit=True,
                    latency_ms=latency_ms,
                    prompt_tokens=0,
                    completion_tokens=0,
                )

        dense_vec = None if mode == "sparse" else self._embedder.embed_query(cleaned)
        sparse_vec = None if mode == "dense" else encode_sparse_bm25(cleaned, is_query=True)

        hits = self._vector_store.search(
            dense_vector=dense_vec,
            sparse_vector=sparse_vec,
            top_k=effective_top_k,
            mode=mode,
            source_filename=source_filename,
        )
        result = self._generator.generate(cleaned, hits)

        if use_cache and self._cache is not None:
            self._cache.set(
                question=cleaned,
                mode=mode,
                top_k=effective_top_k,
                result=result,
                source_filename=source_filename,
            )

        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        return QueryResponse(
            question=cleaned,
            answer=result.answer,
            citations=result.citations,
            grounded=result.grounded,
            mode=mode,
            model_used=result.model_used,
            cache_hit=False,
            latency_ms=latency_ms,
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
        )

    def health(self) -> dict[str, object]:
        """Return live connectivity metadata for vector store and Redis cache."""
        vector_stats = self._vector_store.info()
        redis_ok = self._cache.ping() if self._cache is not None else False
        return {
            "vector_store": vector_stats,
            "redis_connected": redis_ok,
        }
