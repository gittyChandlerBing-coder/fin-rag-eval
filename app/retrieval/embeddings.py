import logging
import math
import re
import zlib
from collections import Counter
from typing import Literal

from google import genai
from google.genai import types
from pydantic import BaseModel, ConfigDict
from tenacity import retry, stop_after_attempt, wait_exponential

logger = logging.getLogger(__name__)

EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_DIM = 768

STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
        "has", "have", "in", "is", "it", "its", "of", "on", "or", "that",
        "the", "to", "was", "were", "will", "with",
    }
)


class SparseEmbedding(BaseModel):
    """Represents an Upstash Vector-ready
      sparse vector with token hash indices and BM25 TF weights."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    indices: list[int]
    values: list[float]


def _l2_normalize(vector: list[float]) -> list[float]:
    """Normalize a vector to unit L2 length (required for truncated Gemini embeddings)."""
    norm = math.sqrt(sum(val * val for val in vector))
    if norm == 0.0:
        return vector
    return [val / norm for val in vector]


def encode_sparse_bm25(
    text: str,
    *,
    is_query: bool = False,
    k1: float = 1.2,
    b: float = 0.75,
    avg_doc_len: float = 80.0,
) -> SparseEmbedding:
    """Create a lightweight BM25-TF sparse vector (paired with Qdrant server-side IDF)."""
    tokens = [
        tok for tok in re.findall(r"[a-z0-9]+", text.lower()) if tok not in STOPWORDS
    ]
    if not tokens:
        return SparseEmbedding(indices=[], values=[])

    term_counts = Counter(tokens)
    doc_len = len(tokens)
    index_weights: dict[int, float] = {}

    for token, freq in term_counts.items():
        token_idx = zlib.crc32(token.encode("utf-8")) & 0x7FFFFFFF
        if is_query:
            weight = 1.0
        else:
            numerator = freq * (k1 + 1.0)
            denominator = freq + k1 * (1.0 - b + b * (doc_len / avg_doc_len))
            weight = numerator / denominator

        index_weights[token_idx] = index_weights.get(token_idx, 0.0) + weight

    sorted_items = sorted(index_weights.items())
    return SparseEmbedding(
        indices=[idx for idx, _ in sorted_items],
        values=[val for _, val in sorted_items],
    )


class GeminiEmbedder:
    """Wrapper around Gemini embedding API with batching, retries, and L2 normalization."""

    def __init__(
        self,
        api_key: str,
        model: str = EMBEDDING_MODEL,
        output_dim: int = EMBEDDING_DIM,
        batch_size: int = 50,
    ) -> None:
        self._client = genai.Client(api_key=api_key)
        self._model = model
        self._output_dim = output_dim
        self._batch_size = batch_size

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        reraise=True,
    )
    def _embed_batch(
        self,
        texts: list[str],
        task_type: Literal["RETRIEVAL_DOCUMENT", "RETRIEVAL_QUERY"],
    ) -> list[list[float]]:
        response = self._client.models.embed_content(
            model=self._model,
            contents=texts,
            config=types.EmbedContentConfig(
                task_type=task_type,
                output_dimensionality=self._output_dim,
            ),
        )
        return [_l2_normalize(list(emb.values)) for emb in response.embeddings]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed PDF chunks in batches using RETRIEVAL_DOCUMENT task type."""
        if not texts:
            return []

        vectors: list[list[float]] = []
        for i in range(0, len(texts), self._batch_size):
            batch = texts[i : i + self._batch_size]
            vectors.extend(self._embed_batch(batch, task_type="RETRIEVAL_DOCUMENT"))

        logger.info("Generated %d dense embeddings (%d dims)", len(vectors), self._output_dim)
        return vectors

    def embed_query(self, query: str) -> list[float]:
        """Embed a single user question using RETRIEVAL_QUERY task type."""
        cleaned = query.strip()
        if not cleaned:
            raise ValueError("Query cannot be empty")
        return self._embed_batch([cleaned], task_type="RETRIEVAL_QUERY")[0]
