import pytest

from app.generation.llm import REFUSAL_MESSAGE
from app.generation.schemas import Citation, GenerationResult
from app.retrieval.vector_store import RetrievedChunk
from eval.metrics import (
    aggregate_results,
    compute_citation_precision,
    compute_fact_recall,
    compute_hit_at_k,
    compute_mrr,
    is_strict_refusal,
    load_golden_dataset,
    normalize_for_fact_check,
    score_case,
)
from eval.runner import (
    EvalRunner,
    QualityThresholds,
    check_quality_gate,
    render_markdown_report,
)
from eval.schemas import EvalCase


def test_load_golden_dataset_validates_tcs_file() -> None:
    cases = load_golden_dataset("eval/golden_tcs_q3.json")

    assert len(cases) == 12
    assert sum(c.answerable for c in cases) == 9
    assert sum(not c.answerable for c in cases) == 3


def test_eval_case_rejects_invalid_combinations() -> None:
    with pytest.raises(ValueError, match="expected_pages"):
        EvalCase(
            id="bad_1",
            category="headline",
            question="What was revenue?",
            answerable=True,
            expected_pages=[],
            expected_facts=["670,870"],
        )

    with pytest.raises(ValueError, match="must not define pages or facts"):
        EvalCase(
            id="bad_2",
            category="refusal_trap",
            question="What is FY27 guidance?",
            answerable=False,
            expected_pages=[3],
            expected_facts=[],
        )


def test_retrieval_metrics_hit_and_mrr() -> None:
    assert compute_hit_at_k([3, 7, 22], [7]) == 1.0
    assert compute_mrr([3, 7, 22], [7]) == pytest.approx(0.5)
    assert compute_mrr([7, 3, 22], [7]) == pytest.approx(1.0)
    assert compute_hit_at_k([1, 2, 3], [15]) == 0.0
    assert compute_mrr([1, 2, 3], [15]) == 0.0
    assert compute_citation_precision([3, 15], [3]) == pytest.approx(0.5)


def test_fact_recall_normalizes_commas_and_unicode_spaces() -> None:
    answer = "INR revenue was ₹670,870 Mn and margin was 25.2\u202f% [1]."

    assert "670870" in normalize_for_fact_check(answer)
    assert "25.2%" in normalize_for_fact_check(answer)
    assert compute_fact_recall(answer, ["670,870", "25.2%"]) == pytest.approx(1.0)
    assert compute_fact_recall(answer, ["670,870", "9.3"]) == pytest.approx(0.5)


def test_strict_refusal_rejects_uncited_hallucination() -> None:
    assert is_strict_refusal(REFUSAL_MESSAGE, grounded=False) is True
    assert is_strict_refusal(REFUSAL_MESSAGE, grounded=True) is False
    assert (
        is_strict_refusal("Infosys operating margin was 21.3%.", grounded=False)
        is False
    )


def test_quality_gate_pass_and_fail() -> None:
    ans_case = EvalCase(
        id="q1",
        category="headline",
        question="What was revenue?",
        answerable=True,
        expected_pages=[3],
        expected_facts=["670,870"],
    )
    trap_case = EvalCase(
        id="q2",
        category="refusal_trap",
        question="FY27 guidance?",
        answerable=False,
    )

    good_rows = [
        score_case(
            case=ans_case,
            mode="hybrid",
            retrieved_pages=[3, 1],
            cited_pages=[3],
            answer="Revenue was 670,870 Mn [1].",
            grounded=True,
            latency_ms=200.0,
            prompt_tokens=100,
            completion_tokens=20,
        ),
        score_case(
            case=trap_case,
            mode="hybrid",
            retrieved_pages=[1, 2],
            cited_pages=[],
            answer=REFUSAL_MESSAGE,
            grounded=False,
            latency_ms=150.0,
            prompt_tokens=90,
            completion_tokens=15,
        ),
    ]
    good_summary = aggregate_results("hybrid", good_rows)
    assert check_quality_gate(good_summary, QualityThresholds()) == []

    bad_rows = [
        score_case(
            case=ans_case,
            mode="hybrid",
            retrieved_pages=[1, 2],
            cited_pages=[],
            answer=REFUSAL_MESSAGE,
            grounded=False,
            latency_ms=200.0,
            prompt_tokens=100,
            completion_tokens=20,
        ),
        score_case(
            case=trap_case,
            mode="hybrid",
            retrieved_pages=[1, 2],
            cited_pages=[],
            answer="Guidance is 12%.",
            grounded=False,
            latency_ms=150.0,
            prompt_tokens=90,
            completion_tokens=15,
        ),
    ]
    bad_summary = aggregate_results("hybrid", bad_rows)
    failures = check_quality_gate(bad_summary, QualityThresholds())
    assert len(failures) == 3


def test_eval_runner_end_to_end_offline() -> None:
    cases = [
        EvalCase(
            id="q_ans",
            category="headline",
            question="What was TCS Q3 FY26 revenue?",
            answerable=True,
            expected_pages=[3],
            expected_facts=["670,870"],
        ),
        EvalCase(
            id="q_trap",
            category="refusal_trap",
            question="What is FY27 guidance?",
            answerable=False,
        ),
    ]

    class FakeEmbedder:
        def embed_query(self, query: str) -> list[float]:
            return [0.5, 0.5]

    class FakeStore:
        def search(self, **kwargs: object) -> list[RetrievedChunk]:
            return [
                RetrievedChunk(
                    chunk_id="c1",
                    source_filename="tcs_q3.pdf",
                    page_number=3,
                    chunk_index=0,
                    text="INR Revenue of 670,870 Mn.",
                    score=0.95,
                )
            ]

    class FakeGenerator:
        def generate(
            self, query: str, chunks: list[RetrievedChunk]
        ) -> GenerationResult:
            if "FY27" in query:
                return GenerationResult(
                    answer=REFUSAL_MESSAGE,
                    citations=[],
                    grounded=False,
                    model_used="openai/gpt-oss-20b",
                    prompt_tokens=80,
                    completion_tokens=12,
                )
            return GenerationResult(
                answer="Revenue was 670,870 Mn [1].",
                citations=[
                    Citation(
                        index=1,
                        chunk_id="c1",
                        source_filename="tcs_q3.pdf",
                        page_number=3,
                        score=0.95,
                        snippet="INR Revenue of 670,870 Mn.",
                    )
                ],
                grounded=True,
                model_used="openai/gpt-oss-20b",
                prompt_tokens=100,
                completion_tokens=18,
            )

    runner = EvalRunner(
        embedder=FakeEmbedder(),  # type: ignore[arg-type]
        vector_store=FakeStore(),  # type: ignore[arg-type]
        generator=FakeGenerator(),  # type: ignore[arg-type]
        request_delay_sec=0.0,
    )

    summary, rows = runner.run_mode(cases, mode="hybrid", top_k=5)
    assert summary.hit_at_k == 1.0
    assert summary.fact_recall == 1.0
    assert summary.refusal_accuracy == 1.0

    report = render_markdown_report(
        dataset_name="golden_tcs_q3.json",
        top_k=5,
        summaries={"hybrid": summary},
        details={"hybrid": rows},
        gate_failures=[],
    )
    assert "**PASS**" in report
    assert "q_ans" in report
    assert "q_trap" in report
