import time
from pathlib import Path

from app.core.config import get_settings
from app.generation.pipeline import RAGPipeline


def main() -> None:
    settings = get_settings()
    pipeline = RAGPipeline.from_settings(settings)

    pdf_path = Path("data/pdfs/tcs_q3.pdf")
    if not pdf_path.exists():
        pdf_files = sorted(Path("data/pdfs").glob("*.pdf"))
        if not pdf_files:
            raise FileNotFoundError("Put tcs_q3.pdf inside data/pdfs/ first.")
        pdf_path = pdf_files[0]

    print(f"Ingesting {pdf_path.name}...")
    summary = pipeline.ingest_pdf(pdf_path)
    print("INGEST SUMMARY:", summary.model_dump())

    # Upstash Vector takes ~1s to make newly upserted vectors searchable
    time.sleep(2)

    question = "What were TCS Q3 FY26 INR revenue, operating margin, and order book TCV?"

    print("\n--- RUN 1 (Expected: Cache MISS) ---")
    r1 = pipeline.query(question, mode="hybrid")
    print(f"cache_hit={r1.cache_hit} | latency={r1.latency_ms}ms | grounded={r1.grounded}")
    print("ANSWER:", r1.answer)
    print("CITATIONS:", [(c.index, c.source_filename, f"p.{c.page_number}") for c in r1.citations])

    print("\n--- RUN 2 (Expected: Cache HIT) ---")
    r2 = pipeline.query(question, mode="hybrid")
    print(f"cache_hit={r2.cache_hit} | latency={r2.latency_ms}ms | tokens={r2.prompt_tokens}")


if __name__ == "__main__":
    main()
