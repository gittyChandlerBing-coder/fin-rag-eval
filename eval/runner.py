import argparse
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from app.core.config import get_settings
from app.generation.llm import GroqGenerator
from app.retrieval.embeddings import GeminiEmbedder, encode_sparse_bm25
from app.retrieval.vector_store import SearchMode, UpstashVectorStore
from eval.metrics import aggregate_results, load_golden_dataset, score_case
from eval.schemas import CaseEvalResult, EvalCase, ModeSummary


class QualityThresholds(BaseModel):
    """Minimum acceptable benchmark scores for passing the evaluation quality gate."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    min_hit_at_k: float = Field(default=0.85, ge=0.0, le=1.0)
    min_fact_recall: float = Field(default=0.75, ge=0.0, le=1.0)
    min_refusal_accuracy: float = Field(default=1.0, ge=0.0, le=1.0)


def check_quality_gate(
    summary: ModeSummary,
    thresholds: QualityThresholds,
) -> list[str]:
    """Return a list of violated thresholds (empty list means quality gate passed)."""
    failures: list[str] = []
    if summary.hit_at_k < thresholds.min_hit_at_k:
        failures.append(
            f"Hit@K {summary.hit_at_k:.2%} < {thresholds.min_hit_at_k:.2%}"
        )
    if summary.fact_recall < thresholds.min_fact_recall:
        failures.append(
            f"Fact Recall {summary.fact_recall:.2%} < {thresholds.min_fact_recall:.2%}"
        )
    if summary.refusal_accuracy < thresholds.min_refusal_accuracy:
        failures.append(
            f"Refusal Accuracy {summary.refusal_accuracy:.2%} "
            f"< {thresholds.min_refusal_accuracy:.2%}"
        )
    return failures


class EvalRunner:
    """Runs golden test cases across retrieval modes without Redis caching."""

    def __init__(
        self,
        *,
        embedder: GeminiEmbedder,
        vector_store: UpstashVectorStore,
        generator: GroqGenerator,
        request_delay_sec: float = 1.5,
    ) -> None:
        self._embedder = embedder
        self._vector_store = vector_store
        self._generator = generator
        self._request_delay_sec = request_delay_sec

    def evaluate_case(
        self,
        case: EvalCase,
        *,
        mode: SearchMode,
        top_k: int = 5,
        source_filename: str | None = None,
    ) -> CaseEvalResult:
        """Execute retrieval + grounded generation for one case and score it."""
        start = time.perf_counter()

        dense_vec = (
            None if mode == "sparse" else self._embedder.embed_query(case.question)
        )
        sparse_vec = (
            None
            if mode == "dense"
            else encode_sparse_bm25(case.question, is_query=True)
        )

        hits = self._vector_store.search(
            dense_vector=dense_vec,
            sparse_vector=sparse_vec,
            top_k=top_k,
            mode=mode,
            source_filename=source_filename,
        )
        generation = self._generator.generate(case.question, hits)
        latency_ms = round((time.perf_counter() - start) * 1000, 2)

        retrieved_pages = [hit.page_number for hit in hits]
        cited_pages = [citation.page_number for citation in generation.citations]

        return score_case(
            case=case,
            mode=mode,
            retrieved_pages=retrieved_pages,
            cited_pages=cited_pages,
            answer=generation.answer,
            grounded=generation.grounded,
            latency_ms=latency_ms,
            prompt_tokens=generation.prompt_tokens,
            completion_tokens=generation.completion_tokens,
        )

    def run_mode(
        self,
        cases: list[EvalCase],
        *,
        mode: SearchMode,
        top_k: int = 5,
        source_filename: str | None = None,
    ) -> tuple[ModeSummary, list[CaseEvalResult]]:
        """Evaluate every golden case under a single retrieval mode."""
        results: list[CaseEvalResult] = []
        for idx, case in enumerate(cases):
            res = self.evaluate_case(
                case,
                mode=mode,
                top_k=top_k,
                source_filename=source_filename,
            )
            results.append(res)
            if self._request_delay_sec > 0 and idx < len(cases) - 1:
                time.sleep(self._request_delay_sec)

        summary = aggregate_results(mode, results)
        return summary, results


def render_markdown_report(
    *,
    dataset_name: str,
    top_k: int,
    summaries: dict[SearchMode, ModeSummary],
    details: dict[SearchMode, list[CaseEvalResult]],
    gate_failures: list[str],
) -> str:
    """Build a clean Markdown comparison scorecard suitable for GitHub READMEs."""
    timestamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    modes = list(summaries.keys())
    verdict = "PASS" if not gate_failures else "FAIL"

    lines = [
        "# Fin-RAG-Eval Benchmark Report",
        "",
        f"- **Dataset:** `{dataset_name}`",
        f"- **Top-K:** `{top_k}`",
        f"- **Generated:** `{timestamp}`",
        f"- **Quality Gate (Primary Mode):** **{verdict}**",
    ]
    if gate_failures:
        lines.append(f"- **Gate Failures:** {', '.join(gate_failures)}")

    lines.extend(["", "## Summary Comparison", ""])
    header = "| Metric | " + " | ".join(m.upper() for m in modes) + " |"
    divider = "|---|" + "|".join("---:" for _ in modes) + "|"
    lines.extend([header, divider])

    metric_rows = [
        ("Hit@K", lambda s: f"{s.hit_at_k:.2%}"),
        ("MRR@K", lambda s: f"{s.mrr_at_k:.4f}"),
        ("Fact Recall", lambda s: f"{s.fact_recall:.2%}"),
        ("Citation Page Precision", lambda s: f"{s.citation_precision:.2%}"),
        ("Refusal Accuracy", lambda s: f"{s.refusal_accuracy:.2%}"),
        ("Grounded Answer Rate", lambda s: f"{s.grounded_answer_rate:.2%}"),
        ("Avg Latency (ms)", lambda s: f"{s.avg_latency_ms:.1f}"),
        ("Total Tokens", lambda s: f"{s.total_tokens}"),
    ]
    for label, formatter in metric_rows:
        vals = " | ".join(formatter(summaries[m]) for m in modes)
        lines.append(f"| {label} | {vals} |")

    for mode in modes:
        lines.extend(
            [
                "",
                f"## Per-Case Breakdown (`{mode.upper()}`)",
                "",
                "| Case ID | Category | Retrieved | Cited | Fact Recall | Refusal OK |",
                "|---|---|---|---|---:|---|",
            ]
        )
        for item in details[mode]:
            fact_str = (
                f"{item.fact_recall:.0%}" if item.fact_recall is not None else "N/A"
            )
            refusal_str = "PASS" if item.refusal_correct else "FAIL"
            lines.append(
                f"| `{item.case_id}` | {item.category} | {item.retrieved_pages} | "
                f"{item.cited_pages} | {fact_str} | {refusal_str} |"
            )

    return "\n".join(lines) + "\n"


def save_reports(
    *,
    output_dir: Path,
    markdown_text: str,
    summaries: dict[SearchMode, ModeSummary],
    details: dict[SearchMode, list[CaseEvalResult]],
    gate_failures: list[str],
) -> tuple[Path, Path]:
    """Write Markdown scorecard and structured JSON trace to disk."""
    output_dir.mkdir(parents=True, exist_ok=True)
    md_path = output_dir / "latest_benchmark.md"
    json_path = output_dir / "latest_benchmark.json"

    md_path.write_text(markdown_text, encoding="utf-8")
    payload = {
        "gate_passed": not gate_failures,
        "gate_failures": gate_failures,
        "summaries": {m: s.model_dump() for m, s in summaries.items()},
        "details": {
            m: [r.model_dump() for r in rows] for m, rows in details.items()
        },
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return md_path, json_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark Dense vs Hybrid RAG performance on a golden dataset."
    )
    parser.add_argument(
        "--dataset",
        default="eval/golden_tcs_q3.json",
        help="Path to golden dataset JSON.",
    )
    parser.add_argument(
        "--source",
        default="tcs_q3.pdf",
        help="Optional source_filename filter (pass empty string for all docs).",
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--delay", type=float, default=1.5)
    parser.add_argument("--output-dir", default="eval/reports")
    parser.add_argument(
        "--enforce-gate",
        action="store_true",
        help="Exit with code 1 if the primary hybrid mode fails quality gates.",
    )
    args = parser.parse_args()

    settings = get_settings()
    cases = load_golden_dataset(args.dataset)
    runner = EvalRunner(
        embedder=GeminiEmbedder(api_key=settings.gemini_api_key.get_secret_value()),
        vector_store=UpstashVectorStore(
            url=settings.upstash_vector_rest_url,
            token=settings.upstash_vector_rest_token.get_secret_value(),
        ),
        generator=GroqGenerator(api_key=settings.groq_api_key.get_secret_value()),
        request_delay_sec=args.delay,
    )

    source_filter = args.source or None
    modes: list[SearchMode] = ["dense", "hybrid"]
    summaries: dict[SearchMode, ModeSummary] = {}
    details: dict[SearchMode, list[CaseEvalResult]] = {}

    for mode in modes:
        print(f"Running {mode.upper()} evaluation on {len(cases)} cases...")
        summary, rows = runner.run_mode(
            cases,
            mode=mode,
            top_k=args.top_k,
            source_filename=source_filter,
        )
        summaries[mode] = summary
        details[mode] = rows

    thresholds = QualityThresholds()
    gate_failures = check_quality_gate(summaries["hybrid"], thresholds)
    report_md = render_markdown_report(
        dataset_name=Path(args.dataset).name,
        top_k=args.top_k,
        summaries=summaries,
        details=details,
        gate_failures=gate_failures,
    )
    md_path, json_path = save_reports(
        output_dir=Path(args.output_dir),
        markdown_text=report_md,
        summaries=summaries,
        details=details,
        gate_failures=gate_failures,
    )

    print("\n" + report_md)
    print(f"Saved reports: {md_path} and {json_path}")

    if args.enforce_gate and gate_failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
