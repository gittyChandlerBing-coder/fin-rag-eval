from pydantic import BaseModel, ConfigDict, Field, field_validator


class ParsedPage(BaseModel):
    """Represents a single extracted page from a PDF document."""

    model_config = ConfigDict(frozen=True)

    source_filename: str = Field(min_length=1)
    page_number: int = Field(ge=1)
    text: str = Field(min_length=1)

    @field_validator("text")
    @classmethod
    def text_must_not_be_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Page text cannot be empty or whitespace only")
        return cleaned


class DocumentChunk(BaseModel):
    """Represents a deterministic, citation-ready chunk ready for embedding."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    chunk_id: str = Field(min_length=1)
    source_filename: str = Field(min_length=1)
    page_number: int = Field(ge=1)
    chunk_index: int = Field(ge=0)
    text: str = Field(min_length=1)

    @field_validator("text")
    @classmethod
    def text_must_not_be_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Chunk text cannot be empty or whitespace only")
        return cleaned
