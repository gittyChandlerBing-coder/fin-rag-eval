import json
import os
from pathlib import Path
from typing import Any

import httpx
import streamlit as st

DEFAULT_API_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")
BENCHMARK_JSON = Path("eval/reports/latest_benchmark.json")
BENCHMARK_MD = Path("eval/reports/latest_benchmark.md")

SAMPLE_QUESTIONS = [
    "What were TCS Q3 FY26 INR revenue, operating margin, and order book TCV?",
    (
        "Under Consolidated Ind AS in INR Crore, what were TCS Revenue, "
        "Net Profit, and Earnings Per Share in Q3 FY26?"
    ),
    "What is TCS official revenue growth guidance for FY27?",
]


def fetch_health(api_url: str) -> dict[str, Any] | None:
    """Call GET /health on the FastAPI backend."""
    try:
        resp = httpx.get(f"{api_url.rstrip('/')}/health", timeout=8.0)
        resp.raise_for_status()
        return dict(resp.json())
    except httpx.HTTPError:
        return None


def ingest_uploaded_pdf(
    api_url: str,
    filename: str,
    content: bytes,
    replace_existing: bool,
) -> dict[str, Any]:
    """Upload a PDF to POST /ingest."""
    resp = httpx.post(
        f"{api_url.rstrip('/')}/ingest",
        params={"replace_existing": replace_existing},
        files={"file": (filename, content, "application/pdf")},
        timeout=180.0,
    )
    resp.raise_for_status()
    return dict(resp.json())


def run_query(
    api_url: str,
    *,
    question: str,
    top_k: int,
    mode: str,
    source_filename: str | None,
    use_cache: bool,
) -> dict[str, Any]:
    """Send a question to POST /query and return the grounded JSON payload."""
    payload: dict[str, Any] = {
        "question": question,
        "top_k": top_k,
        "mode": mode,
        "use_cache": use_cache,
    }
    if source_filename:
        payload["source_filename"] = source_filename

    resp = httpx.post(
        f"{api_url.rstrip('/')}/query",
        json=payload,
        timeout=60.0,
    )
    resp.raise_for_status()
    return dict(resp.json())


def render_sidebar() -> tuple[str, str, int, bool, str]:
    """Render backend settings, live health status, and PDF upload panel."""
    with st.sidebar:
        st.title("Fin-RAG-Eval")
        st.caption("Hybrid RAG + Verified Citations + Eval Harness")

        api_url = st.text_input("FastAPI Backend URL", value=DEFAULT_API_URL)

        st.subheader("System Health")
        health = fetch_health(api_url)
        if health is None:
            st.error("API offline — start uvicorn on port 8000.")
        else:
            vec = health.get("vector_store", {})
            c1, c2 = st.columns(2)
            c1.metric("Vectors", vec.get("vector_count", 0))
            c2.metric("Redis", "ON" if health.get("redis_connected") else "OFF")
            st.caption(
                f"Dim: {vec.get('dimension', '?')} | "
                f"Env: {health.get('app_env', 'dev')}"
            )

        st.divider()
        st.subheader("Upload Financial PDF")
        uploaded = st.file_uploader("Choose a .pdf report", type=["pdf"])
        replace_existing = st.checkbox("Replace existing chunks", value=True)
        if st.button("Ingest PDF", disabled=uploaded is None, use_container_width=True):
            if uploaded is not None:
                with st.spinner(f"Parsing & indexing {uploaded.name}..."):
                    try:
                        summary = ingest_uploaded_pdf(
                            api_url,
                            uploaded.name,
                            uploaded.getvalue(),
                            replace_existing,
                        )
                        st.success(
                            f"Indexed {summary['chunks_indexed']} chunks "
                            f"from {summary['pages_parsed']} pages "
                            f"({summary['latency_ms']:.0f} ms)"
                        )
                    except httpx.HTTPError as exc:
                        st.error(f"Ingest failed: {exc}")

        st.divider()
        st.subheader("Retrieval Controls")
        mode = st.selectbox("Search Mode", options=["hybrid", "dense", "sparse"])
        top_k = st.slider("Top-K Chunks", min_value=1, max_value=10, value=5)
        use_cache = st.toggle("Use Upstash Redis Cache", value=True)
        source_filter = st.text_input(
            "Filter by filename (optional)",
            placeholder="e.g. tcs_q3.pdf",
        )

    return api_url, mode, top_k, use_cache, source_filter.strip()


def render_qa_tab(
    api_url: str,
    mode: str,
    top_k: int,
    use_cache: bool,
    source_filter: str,
) -> None:
    """Render the interactive financial Q&A interface with verified citations."""
    st.subheader("Ask Your Financial Reports")

    cols = st.columns(3)
    labels = ["Headline Metrics", "Ind AS Crore Trap", "FY27 Refusal Trap"]
    for col, label, sample_q in zip(cols, labels, SAMPLE_QUESTIONS, strict=True):
        if col.button(label, use_container_width=True):
            st.session_state["question_input"] = sample_q

    question = st.text_area(
        "Question",
        key="question_input",
        height=90,
        placeholder="Ask about revenue, margins, cash flow, or client metrics...",
    )

    if st.button("Run Query", type="primary"):
        if not question.strip():
            st.warning("Enter a question first.")
            return

        with st.spinner(f"Searching ({mode.upper()}) & generating grounded answer..."):
            try:
                result = run_query(
                    api_url,
                    question=question.strip(),
                    top_k=top_k,
                    mode=mode,
                    source_filename=source_filter or None,
                    use_cache=use_cache,
                )
            except httpx.HTTPError as exc:
                st.error(f"Query failed: {exc}")
                return

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Status", "Grounded" if result["grounded"] else "Refused")
        m2.metric("Cache", "HIT" if result["cache_hit"] else "MISS")
        m3.metric("Latency", f"{result['latency_ms']:.0f} ms")
        total_tok = int(result["prompt_tokens"]) + int(result["completion_tokens"])
        m4.metric("Tokens", total_tok)

        st.markdown("### Answer")
        if result["grounded"]:
            st.success(result["answer"])
        else:
            st.warning(result["answer"])

        citations = result.get("citations", [])
        if citations:
            st.markdown("### Verified Citations")
            for cite in citations:
                title = (
                    f"[{cite['index']}] {cite['source_filename']} "
                    f"— Page {cite['page_number']} (score: {cite['score']:.4f})"
                )
                with st.expander(title):
                    st.write(cite["snippet"])
                    st.caption(f"Chunk ID: `{cite['chunk_id']}`")


def render_benchmark_tab() -> None:
    """Display the latest Dense vs Hybrid automated evaluation scorecard."""
    st.subheader("Dense vs. Hybrid Evaluation Scorecard")
    if not BENCHMARK_JSON.exists():
        st.info(
            "No benchmark report found yet. "
            "Run `python -m eval.runner --source tcs_q3.pdf` to generate one."
        )
        return

    data = json.loads(BENCHMARK_JSON.read_text(encoding="utf-8"))
    summaries = data.get("summaries", {})
    dense = summaries.get("dense")
    hybrid = summaries.get("hybrid")

    if dense and hybrid:
        gate_label = "PASS" if data.get("gate_passed") else "FAIL"
        st.caption(f"Primary Quality Gate Status: **{gate_label}**")

        c1, c2, c3, c4 = st.columns(4)
        fact_delta = (hybrid["fact_recall"] - dense["fact_recall"]) * 100
        cite_delta = (
            hybrid["citation_precision"] - dense["citation_precision"]
        ) * 100
        c1.metric(
            "Hybrid Fact Recall",
            f"{hybrid['fact_recall']:.1%}",
            delta=f"{fact_delta:+.1f}% vs Dense",
        )
        c2.metric(
            "Citation Precision",
            f"{hybrid['citation_precision']:.1%}",
            delta=f"{cite_delta:+.1f}% vs Dense",
        )
        c3.metric("Hit@K", f"{hybrid['hit_at_k']:.1%}")
        c4.metric("Refusal Accuracy", f"{hybrid['refusal_accuracy']:.1%}")

    if BENCHMARK_MD.exists():
        st.divider()
        st.markdown(BENCHMARK_MD.read_text(encoding="utf-8"))


def main() -> None:
    st.set_page_config(
        page_title="Fin-RAG-Eval",
        page_icon="📊",
        layout="wide",
    )
    api_url, mode, top_k, use_cache, source_filter = render_sidebar()

    qa_tab, bench_tab = st.tabs(["Financial Q&A", "Eval Benchmark"])
    with qa_tab:
        render_qa_tab(api_url, mode, top_k, use_cache, source_filter)
    with bench_tab:
        render_benchmark_tab()


if __name__ == "__main__":
    main()
