# Fin-RAG-Eval

Production-grade Hybrid RAG pipeline and automated evaluation harness for financial reports and investor presentations, built on a 100% free cloud stack.

## Architecture

```text
Offline Ingestion Pipeline
  PDF -> PyMuPDF4LLM (Table-Aware Markdown) -> Recursive Chunker (SHA-256 IDs)
      -> Gemini Embedding (768-dim MRL + L2 Norm) + Pure-Python BM25-TF Sparse
      -> Delete-by-Source Cleanup -> Upstash Vector (Hybrid Index) -> Redis Version Bump O(1)

Online Query Pipeline
  Streamlit UI -> FastAPI (/query) -> Upstash Redis Cache (Fail-Open, Versioned Key)
      -> [Cache Miss] Hybrid Search (Dense Cosine + Sparse IDF + RRF Fusion)
      -> Groq LLM (Strict Grounding + Unicode Citation Verifier) -> Verified Answer

Automated Evaluation Harness
  Golden Dataset (Factual + Unanswerable Traps) -> EvalRunner (Dense vs Hybrid, Cache OFF)
      -> Hit@K, MRR@K, Fact Recall, Citation Page Precision, Refusal Accuracy -> Quality Gate
