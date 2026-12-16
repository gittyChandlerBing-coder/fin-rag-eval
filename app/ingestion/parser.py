import logging
from pathlib import Path

import pymupdf4llm

from app.ingestion.schemas import ParsedPage

logger = logging.getLogger(__name__)


def parse_pdf(file_path: Path | str) -> list[ParsedPage]:
    """Extract page-by-page Markdown text (including tables) from a digital PDF."""
    path = Path(file_path)

    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"PDF file not found:{path}")

    if path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a .pdf file, got: {path.suffix or 'no extension'}")

    raw_pages = pymupdf4llm.to_markdown(str(path), page_chunks=True)
    parsed_pages: list[ParsedPage] = []

    for page_num, page_data in enumerate(raw_pages, start=1):
        raw_text = str(page_data.get("text", "")).strip()
        if not raw_text:
            logger.warning(
                "Skipping blank or image-only page %d in %s",
                page_num,
                path.name,
            )
            continue

        parsed_pages.append(
            ParsedPage(
                source_filename=path.name,
                page_number=page_num,
                text=raw_text,
            )
        )

    if not parsed_pages:
        raise ValueError(
            f"No extractable text found in {path.name}.It may be a scanned image-only PDF."
        )

    logger.info("Parsed %d non-empty pages from %s", len(parsed_pages), path.name)
    return parsed_pages
