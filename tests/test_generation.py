from types import SimpleNamespace

import pytest

from app.core import cache as cache_module
from app.core.cache import RedisQueryCache
from app.generation import llm
from app.generation.llm import (
    REFUSAL_MESSAGE,
    GroqGenerator,
    extract_verified_citations,
)
from app.generation.pipeline import RAGPipeline
from app.generation.schemas import Citation, GenerationResult
from app.retrieval.vector_store import RetrievedChunk


class FakeRedis:
    """In-memory mock of Upstash Redis supporting get, set, incr, and ping."""

    def __init__(self) -> None:
        self.store: dict[str, str] = {}

    def get(self, key: str) -> str | None:
        return self.store.get(key)

    def set(self, key: str, value: str, ex: int | None = None) -> bool:
        self.store[key] = value
        return True

    def incr(self, key: str) -> int:
        new_val = int(self.store.get(key, "0")) + 1
        self.store[key] = str(new_val)
        return new_val

    def ping(self) -> bool:
        return True


class BrokenRedis:
    """Simulates a Redis outage to verify fail-open behavior."""

    def get(self, key: str) -> None:
        raise ConnectionError("Redis unreachable")

    def set(self, key: str, value: str, ex: int | None = None) -> None:
        raise ConnectionError("Redis unreachable")

    def incr(self, key: str) -> None:
        raise ConnectionError("Redis unreachable")

    def ping(self) -> None:
        raise ConnectionError("Redis unreachable")


def _sample_chunks() -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            chunk_id="chunk-1",
            source_filename="tcs_q3.pdf",
            page_number=3,
            chunk_index=0,
            text="INR Revenue of 670,870 Mn. Operating Margin at 25.2%.",
            score=0.95,
        ),
        RetrievedChunk(
            chunk_id="chunk-2",
            source_filename="tcs_q3.pdf",
            page_number=15,
            chunk_index=1,
            text="Free Cash Flow stood at 124,230 Mn in Q3 FY26.",
            score=0.88,
        ),
    ]


def test_extract_verified_citations_normalizes_unicode_and_drops_invalid() -> None:
    chunks = _sample_chunks()
    answer = "Revenue was 670,870 Mn 【1】 and FCF was 124,230 Mn [1, 2] [9]."

    citations = extract_verified_citations(answer, chunks)

    assert [c.index for c in citations] == [1, 2]
    assert citations[0].page_number == 3
    assert citations[1].page_number == 15


def test_groq_generator_empty_chunks_short_circuits_without_api_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    called = False

    class FailIfCalledClient:
        def __init__(self, api_key: str) -> None:
            self.chat = SimpleNamespace(
                completions=SimpleNamespace(create=self._create)
            )

        def _create(self, **kwargs: object) -> None:
            nonlocal called
            called = True
            raise AssertionError("LLM API must not be called on empty context")

    monkeypatch.setattr(llm, "Groq", FailIfCalledClient)

    generator = GroqGenerator(api_key="test-key")
    result = generator.generate("What was Q3 FY26 revenue?", [])

    assert called is False
    assert result.answer == REFUSAL_MESSAGE
    assert result.grounded is False
    assert result.citations == []


def test_groq_generator_grounds_answer_and_normalizes_brackets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeGroqClient:
        def __init__(self, api_key: str) -> None:
            assert api_key == "test-key"
            self.chat = SimpleNamespace(
                completions=SimpleNamespace(create=self._create)
            )

        def _create(self, **kwargs: object) -> SimpleNamespace:
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content="TCS Q3 FY26 revenue was 670,870 Mn 【1】."
                        )
                    )
                ],
                usage=SimpleNamespace(prompt_tokens=120, completion_tokens=24),
            )

    monkeypatch.setattr(llm, "Groq", FakeGroqClient)

    generator = GroqGenerator(api_key="test-key")
    result = generator.generate("What was Q3 FY26 revenue?", _sample_chunks())

    assert result.grounded is True
    assert "[1]" in result.answer
    assert "【1】" not in result.answer
    assert len(result.citations) == 1
    assert result.citations[0].page_number == 3
    assert result.prompt_tokens == 120
    assert result.completion_tokens == 24


def test_redis_cache_normalizes_queries_and_invalidates_on_version_bump(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_redis = FakeRedis()
    monkeypatch.setattr(cache_module, "Redis", lambda url, token: fake_redis)

    cache = RedisQueryCache(url="https://test-redis.upstash.io", token="tok")
    sample_result = GenerationResult(
        answer="Revenue was 670,870 Mn [1].",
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
        model_used="openai/gpt-oss-20b",
        prompt_tokens=100,
        completion_tokens=20,
    )

    cache.set(
        question="What was TCS Q3 FY26 revenue?",
        mode="hybrid",
        top_k=5,
        result=sample_result,
    )

    hit = cache.get(
        question="  what   WAS tcs q3 fy26 revenue? ",
        mode="hybrid",
        top_k=5,
    )
    assert hit is not None
    assert hit.answer == sample_result.answer

    # O(1) version bump invalidates all previous entries immediately
    assert cache.bump_version() == 1
    assert cache.get(question="What was TCS Q3 FY26 revenue?", mode="hybrid", top_k=5) is None


def test_redis_cache_fails_open_on_connection_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cache_module, "Redis", lambda url, token: BrokenRedis())

    cache = RedisQueryCache(url="https://down-redis.upstash.io", token="tok")
    result = GenerationResult(
        answer=REFUSAL_MESSAGE,
        citations=[],
        grounded=False,
        model_used="openai/gpt-oss-20b",
    )

    assert cache.get(question="revenue?", mode="hybrid", top_k=5) is None
    cache.set(question="revenue?", mode="hybrid", top_k=5, result=result)
    assert cache.bump_version() == 0
    assert cache.ping() is False


def test_pipeline_query_cache_miss_then_hit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_redis = FakeRedis()
    monkeypatch.setattr(cache_module, "Redis", lambda url, token: fake_redis)
    cache = RedisQueryCache(url="https://test-redis.upstash.io", token="tok")

    calls = {"embed": 0, "search": 0, "generate": 0}

    class FakeEmbedder:
        def embed_query(self, query: str) -> list[float]:
            calls["embed"] += 1
            return [0.5, 0.5]

    class FakeStore:
        def search(self, **kwargs: object) -> list[RetrievedChunk]:
            calls["search"] += 1
            return _sample_chunks()

    class FakeGenerator:
        def generate(
            self, query: str, chunks: list[RetrievedChunk]
        ) -> GenerationResult:
            calls["generate"] += 1
            return GenerationResult(
                answer="Operating margin was 25.2% [1].",
                citations=[
                    Citation(
                        index=1,
                        chunk_id="chunk-1",
                        source_filename="tcs_q3.pdf",
                        page_number=3,
                        score=0.95,
                        snippet="Operating Margin at 25.2%.",
                    )
                ],
                grounded=True,
                model_used="openai/gpt-oss-20b",
                prompt_tokens=150,
                completion_tokens=18,
            )

    pipeline = RAGPipeline(
        embedder=FakeEmbedder(),  # type: ignore[arg-type]
        vector_store=FakeStore(),  # type: ignore[arg-type]
        generator=FakeGenerator(),  # type: ignore[arg-type]
        cache=cache,
    )

    first = pipeline.query("What was the operating margin?")
    second = pipeline.query("What was the operating margin?")

    assert first.cache_hit is False
    assert first.prompt_tokens == 150
    assert second.cache_hit is True
    assert second.prompt_tokens == 0
    assert second.answer == first.answer
    assert calls == {"embed": 1, "search": 1, "generate": 1}
