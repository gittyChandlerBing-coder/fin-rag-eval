from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.retrieval.vector_store import SearchMode


class EvalCase(BaseModel):
    """Single golden test case for automated RAG evaluation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(min_length=1)
    category: str = Field(min_length=1)
    question: str = Field(min_length=1)
    answerable: bool
    expected_pages: list[int] = Field(default_factory=list)
    expected_facts: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_answerable_fields(self) -> "EvalCase":
        if self.answerable and not self.expected_pages:
            raise ValueError(f"Answerable case '{self.id}' must define expected_pages")
        if self.answerable and not self.expected_facts:
            raise ValueError(f"Answerable case '{self.id}' must define expected_facts")
        if not self.answerable and (self.expected_pages or self.expected_facts):
            raise ValueError(
                f"Unanswerable case '{self.id}' must not define pages or facts"
            )
        return self


class CaseEvalResult(BaseModel):
    """Per-question evaluation scores and diagnostic trace."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    case_id: str
    category: str
    question: str
    answerable: bool
    mode: SearchMode
    retrieved_pages: list[int]
    cited_pages: list[int]
    answer: str
    grounded: bool
    hit_at_k: float | None
    mrr_at_k: float | None
    fact_recall: float | None
    citation_precision: float | None
    refusal_correct: bool
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int


class ModeSummary(BaseModel):
    """Aggregated benchmark scorecard for one retrieval mode."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    mode: SearchMode
    total_cases: int
    answerable_cases: int
    unanswerable_cases: int
    hit_at_k: float
    mrr_at_k: float
    fact_recall: float
    citation_precision: float
    refusal_accuracy: float
    grounded_answer_rate: float
    avg_latency_ms: float
    total_tokens: int
