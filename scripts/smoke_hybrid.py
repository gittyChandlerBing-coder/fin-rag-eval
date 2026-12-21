from pathlib import Path

from app.core.config import get_settings
from app.ingestion.chunker import chunk_pages
from app.ingestion.parser import parse_pdf
from app.ingestion.schemas import ParsedPage
from app.retrieval.embeddings import GeminiEmbedder, encode_sparse_bm25
from app.retrieval.vector_store import UpstashVectorStore


def main() -> None:
    settings = get_settings()
    embedder = GeminiEmbedder(api_key=settings.gemini_api_key.get_secret_value())
    store = UpstashVectorStore(
        url=settings.upstash_vector_rest_url,
        token=settings.upstash_vector_rest_token.get_secret_value(),
    )

    pdf_files = sorted(Path("data/pdfs").glob("*.pdf"))
    if pdf_files:
        pages = parse_pdf(pdf_files[0])[:5]
        print(f"Loaded first {len(pages)} pages from {pdf_files[0].name}")
    else:
        pages = [
            ParsedPage(
                source_filename="demo_fy26.pdf",
                page_number=1,
                text="Q3 FY26 revenue grew 6.1% YoY to Rs 63,973 crore. EBITDA margin was 24.5%.",
            ),
            ParsedPage(
                source_filename="demo_fy26.pdf",
                page_number=2,
                text="Note 14.2: Attrition dropped to 12.1%. Headcount stood at 607,354 employees.",
            ),
        ]
        print("No PDF in data/pdfs/ — using synthetic financial pages.")

    chunks = chunk_pages(
        pages,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    dense_vecs = embedder.embed_documents([c.text for c in chunks])
    sparse_vecs = [encode_sparse_bm25(c.text) for c in chunks]

    upserted = store.upsert_chunks(chunks, dense_vecs, sparse_vecs, replace_existing=True)
    print(f"Upserted {upserted} chunks. Index info: {store.info()}\n")

    query = "What was the revenue, profit, or margin in this report?"
    q_dense = embedder.embed_query(query)
    q_sparse = encode_sparse_bm25(query, is_query=True)

    for mode in ("dense", "hybrid"):
        hits = store.search(dense_vector=q_dense, sparse_vector=q_sparse, top_k=3, mode=mode)
        print(f"=== {mode.upper()} SEARCH TOP 3 ===")
        for i, hit in enumerate(hits, start=1):
            snippet = hit.text.replace("\n", " ")[:110]
            print(
                f"{i}. [score={hit.score:.4f}] "
                f"{hit.source_filename} p.{hit.page_number}: {snippet}..."
            )
        print()


if __name__ == "__main__":
    main()
