import pytest
from pydantic import ValidationError

from app.core.config import Settings, get_settings

# Saare tests ke liye common valid dummy env vars
VALID_ENV = {
    "APP_ENV": "development",
    "LOG_LEVEL": "INFO",
    "UPSTASH_VECTOR_REST_URL":"https://your-vector-index.upstash.io",
    "UPSTASH_VECTOR_REST_TOKEN": "test_upstash_vector_token",
    "QDRANT_COLLECTION": "fin_rag_documents",
    "GEMINI_API_KEY": "your_gemini_api_key",
    "GROQ_API_KEY": "test_groq_key",
    "UPSTASH_REDIS_REST_URL": "https://your-instance.upstash.io",
    "UPSTASH_REDIS_REST_TOKEN": "your_upstash_token",
    "LANGFUSE_PUBLIC_KEY": "pk-lf-xxxx",
    "LANGFUSE_SECRET_KEY": "sk-lf-xxxx",
    "LANGFUSE_HOST": "https://cloud.langfuse.com",
    "CHUNK_SIZE": "500",
    "CHUNK_OVERLAP": "75",
    "TOP_K_RETRIEVAL": "5",
}


def set_valid_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key, value in VALID_ENV.items():
        monkeypatch.setenv(key, value)


def test_valid_settings_and_secret_masking(monkeypatch: pytest.MonkeyPatch) -> None:
    set_valid_env(monkeypatch)
    settings = Settings(_env_file=None)

    assert settings.app_env == "development"
    assert settings.chunk_size == 500
    # Confirm karo ki Api key print hone par masked rahe,
    # asli value sirf .get_secret_value() se mile
    assert str(settings.groq_api_key) == "**********"
    assert settings.groq_api_key.get_secret_value() == "test_groq_key"


def test_chunk_overlap_greater_than_or_equal_to_chunk_size_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    set_valid_env(monkeypatch)
    monkeypatch.setenv("CHUNK_SIZE", "100")
    monkeypatch.setenv("CHUNK_OVERLAP", "100")
    with pytest.raises(ValidationError, match="chunk_overlap must be smaller than chunk_size"):
        Settings(_env_file=None)


def test_missing_required_api_key_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    set_valid_env(monkeypatch)
    monkeypatch.delenv("GROQ_API_KEY")

    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_get_settings_cache_can_be_clear(monkeypatch: pytest.MonkeyPatch) -> None:
    get_settings.cache_clear()
    set_valid_env(monkeypatch)
    first = get_settings()

    # bina cache_clear() kiye same object milna chaiye (RAM se)
    assert get_settings() is first

    # Cache clear karne par naya object banna chahiye
    get_settings.cache_clear()
    assert get_settings() is not first
