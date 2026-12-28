import json
import re
from pathlib import Path

from app.generation.llm import REFUSAL_MESSAGE
from app.retrieval.vector_store import SearchMode
from eval.schemas import CaseEvalResult, EvalCase, ModeSummary


def load_golden_dataset(path: Path | str) -> list[EvalCase]:
    """Load and validate golden evaluation test cases from a JSON file."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Golden dataset not found: {file_path}")

    raw_items = json.loads(file_path.read_text(encoding="utf-8"))
    if not isinstance(raw_items, list) or not raw_items:
        raise ValueError("Golden dataset JSON must be a non-empty list")

    return [EvalCase.model_validate(item) for item in raw_items]


def normalize_for_fact_check(text: str) -> str:
    """Normalize numbers, percent spacing, and whitespace for stable fact matching."""
    lowered = text.lower()
    no_digit_commas = re.sub(r"(?<=\d),(?=\d)", "", lowered)
    tight_percent = re.sub(r"\s+%", "%", no_digit_commas)
    return " ".join(tight_percent.split())


def compute_hit_at_k(retrieved_pages: list[int], expected_pages: list[int]) -> float:
    """Return 1.0 if at least one expected page appears in retrieved Top-K pages."""
    expected_set = set(expected_pages)
    if not expected_set:
        return 0.0
    return 1.0 if any(page in expected_set for page in retrieved_pages) else 0.0


def compute_mrr(retrieved_pages: list[int], expected_pages: list[int]) -> float:
    """Return reciprocal rank (1/rank) of the first retrieved hit on an expected page."""
    expected_set = set(expected_pages)
    for rank, page in enumerate(retrieved_pages, start=1):
        if page in expected_set:
            return 1.0 / rank
    return 0.0


def compute_fact_recall(answer: str, expected_facts: list[str]) -> float:
    """Return fraction of expected factual strings present in the generated answer."""
    if not expected_facts:
        return 0.0
    normalized_answer = normalize_for_fact_check(answer)
    matched = sum(
        1
        for fact in expected_facts
        if normalize_for_fact_check(fact) in normalized_answer
    )
    return matched / len(expected_facts)


def compute_citation_precision(
    cited_pages: list[int],
    expected_pages: list[int],
) -> float:
    """Return fraction of verified cited pages that match ground-truth expected pages."""
    if not cited_pages:
        return 0.0
    expected_set = set(expected_pages)
    valid_hits = sum(1 for page in cited_pages if page in expected_set)
    return valid_hits / len(cited_pages)


def is_strict_refusal(answer: str, grounded: bool) -> bool:
    """Verify a true refusal (ungrounded AND explicit refusal wording, not hallucination)."""
    return (not grounded) and (REFUSAL_MESSAGE.lower() in answer.lower())


def score_case(
    *,
    case: EvalCase,
    mode: SearchMode,
    retrieved_pages: list[int],
    cited_pages: list[int],
    answer: str,
    grounded: bool,
    latency_ms: float,
    prompt_tokens: int,
    completion_tokens: int,
) -> CaseEvalResult:
    """Compute all retrieval and generation metrics for a single evaluated case."""
    refused = is_strict_refusal(answer, grounded)

    if case.answerable:
        hit_at_k: float | None = compute_hit_at_k(retrieved_pages, case.expected_pages)
        mrr_at_k: float | None = compute_mrr(retrieved_pages, case.expected_pages)
        fact_recall: float | None = compute_fact_recall(answer, case.expected_facts)
        citation_precision: float | None = compute_citation_precision(
            cited_pages, case.expected_pages
        )
        refusal_correct = not refused
    else:
        hit_at_k = None
        mrr_at_k = None
        fact_recall = None
        citation_precision = None
        refusal_correct = refused

    return CaseEvalResult(
        case_id=case.id,
        category=case.category,
        question=case.question,
        answerable=case.answerable,
        mode=mode,
        retrieved_pages=retrieved_pages,
        cited_pages=cited_pages,
        answer=answer,
        grounded=grounded,
        hit_at_k=hit_at_k,
        mrr_at_k=mrr_at_k,
        fact_recall=fact_recall,
        citation_precision=citation_precision,
        refusal_correct=refusal_correct,
        latency_ms=latency_ms,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
    )


def aggregate_results(
    mode: SearchMode,
    results: list[CaseEvalResult],
) -> ModeSummary:
    """Aggregate per-case evaluation scores into a single ModeSummary scorecard."""
    if not results:
        raise ValueError("Cannot aggregate an empty list of evaluation results")

    answerable = [r for r in results if r.answerable]
    unanswerable = [r for r in results if not r.answerable]

    def _mean(values: list[float]) -> float:
        return round(sum(values) / len(values), 4) if values else 0.0

    hit_scores = [r.hit_at_k for r in answerable if r.hit_at_k is not None]
    mrr_scores = [r.mrr_at_k for r in answerable if r.mrr_at_k is not None]
    fact_scores = [r.fact_recall for r in answerable if r.fact_recall is not None]
    cite_scores = [
        r.citation_precision for r in answerable if r.citation_precision is not None
    ]
    refusal_scores = [1.0 if r.refusal_correct else 0.0 for r in unanswerable]
    grounded_scores = [1.0 if r.grounded else 0.0 for r in answerable]

    avg_latency = round(sum(r.latency_ms for r in results) / len(results), 2)
    total_tokens = sum(r.prompt_tokens + r.completion_tokens for r in results)

    return ModeSummary(
        mode=mode,
        total_cases=len(results),
        answerable_cases=len(answerable),
        unanswerable_cases=len(unanswerable),
        hit_at_k=_mean(hit_scores),
        mrr_at_k=_mean(mrr_scores),
        fact_recall=_mean(fact_scores),
        citation_precision=_mean(cite_scores),
        refusal_accuracy=_mean(refusal_scores),
        grounded_answer_rate=_mean(grounded_scores),
        avg_latency_ms=avg_latency,
        total_tokens=total_tokens,
    )
