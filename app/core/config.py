from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )
    app_env: Literal["development", "staging", "production"] = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    # Qdrant Cloud
    qdrant_url: str
    qdrant_api_key: SecretStr
    qdrant_collection: str = "fin_documents"

    # Embeddings & LLM Providers
    gemini_api_key: SecretStr
    groq_api_key: SecretStr

    # Upstash Redis
    upstash_redis_rest_url: str
    upstash_redis_rest_token: SecretStr

    # Langfuse Cloud
    langfuse_public_key: str
    langfuse_secret_key: SecretStr
    langfuse_host: str = "https://cloud.langfuse.com"

    # Chunking & Retrieval Parameters
    chunk_size: int = Field(default=500, gt=0)
    chunk_overlap: int = Field(default=75, ge=0)
    top_k_retrieval: int = Field(default=5, ge=1, le=20)

    @model_validator(mode="after")
    def validate_chunk_parameters(self) -> "Settings":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
