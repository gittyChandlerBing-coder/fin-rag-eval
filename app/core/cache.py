import hashlib
import logging

from upstash_redis import Redis

from app.generation.schemas import GenerationResult

logger = logging.getLogger(__name__)

CORPUS_VERSION_KEY = "rag:corpus_version"


class RedisQueryCache:
    """Fail-open Upstash Redis cache with O(1) versioned invalidation on re-ingest."""

    def __init__(self, url: str, token: str, ttl_seconds: int = 3600) -> None:
        self._client = Redis(url=url, token=token)
        self._ttl_seconds = ttl_seconds

    def get_version(self) -> str:
        """Read the current corpus version counter (defaults to '0' if unset or offline)."""
        try:
            value = self._client.get(CORPUS_VERSION_KEY)
            return str(value) if value is not None else "0"
        except Exception as exc:
            logger.warning("Redis get_version failed (failing open): %s", exc)
            return "0"

    def bump_version(self) -> int:
        """Increment corpus version in O(1) to invalidate all previous query cache keys."""
        try:
            new_version = int(self._client.incr(CORPUS_VERSION_KEY))
            logger.info("Bumped Redis corpus cache version to %d", new_version)
            return new_version
        except Exception as exc:
            logger.warning("Redis bump_version failed (failing open): %s", exc)
            return 0

    def _build_key(
        self,
        *,
        version: str,
        question: str,
        mode: str,
        top_k: int,
        source_filename: str | None,
    ) -> str:
        normalized_q = " ".join(question.lower().split())
        source_part = source_filename or "*"
        raw = f"v{version}::{mode}::{top_k}::{source_part}::{normalized_q}"
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]
        return f"rag:q:v{version}:{digest}"

    def get(
        self,
        *,
        question: str,
        mode: str,
        top_k: int,
        source_filename: str | None = None,
    ) -> GenerationResult | None:
        """Return a cached GenerationResult on hit, or None on miss/error."""
        try:
            version = self.get_version()
            key = self._build_key(
                version=version,
                question=question,
                mode=mode,
                top_k=top_k,
                source_filename=source_filename,
            )
            cached = self._client.get(key)
            if not cached or not isinstance(cached, str):
                return None
            return GenerationResult.model_validate_json(cached)
        except Exception as exc:
            logger.warning("Redis cache get failed (failing open): %s", exc)
            return None

    def set(
        self,
        *,
        question: str,
        mode: str,
        top_k: int,
        result: GenerationResult,
        source_filename: str | None = None,
    ) -> None:
        """Store a GenerationResult JSON payload in Redis with a fixed TTL."""
        try:
            version = self.get_version()
            key = self._build_key(
                version=version,
                question=question,
                mode=mode,
                top_k=top_k,
                source_filename=source_filename,
            )
            self._client.set(key, result.model_dump_json(), ex=self._ttl_seconds)
        except Exception as exc:
            logger.warning("Redis cache set failed (failing open): %s", exc)

    def ping(self) -> bool:
        """Check whether Upstash Redis is reachable for health checks."""
        try:
            return bool(self._client.ping())
        except Exception as exc:
            logger.warning("Redis ping failed: %s", exc)
            return False
