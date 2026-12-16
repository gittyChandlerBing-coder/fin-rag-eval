from pathlib import Path

import pytest

from app.ingestion import parser
from app.ingestion.chunker import chunk_pages, generate_chunk_id
from app.ingestion.schemas import ParsedPage


def test_parse_pdf_missing_file_raises() -> None:
    with pytest.raises(FileNotFoundError):
        parser.parse_pdf("data/pdfs/does_not_exist.pdf")


def test_parse_pdf_non_pdf_extension_raises(tmp_path: Path) -> None:
    txt_file = tmp_path / "notes.txt"
    txt_file.write_text("not a pdf", encoding="utf-8")

    with pytest.raises(ValueError, match=r"Expected a \.pdf file"):
        parser.parse_pdf(txt_file)


def test_parse_pdf_skips_blank_pages_and_preserves_page_numbers(
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_pdf = tmp_path/ "tcs_q3.pdf"
    fake_pdf.write_bytes(b"%PDF-1.4")

    def fake_to_markdown(_path: str, page_chunks: bool = True) -> list [dict[str,str]]:
        assert page_chunks is True
        return [
            {"text": "   \n    "},
            {"text": "| Metric | Q3 FY26 | \n | Revenue | 63,973 cr |"},
        ]

    monkeypatch.setattr(parser.pymupdf4llm, "to_markdown", fake_to_markdown)

    pages = parser.parse_pdf(fake_pdf)

    assert len(pages) == 1
    assert pages[0].source_filename =="tcs_q3.pdf"
    assert pages[0].page_number ==2
    assert "63,973 cr" in pages[0].text

def test_chunk_pages_is_deterministic_and_preserves_metadata() -> None:
    page = ParsedPage(
        source_filename="tcs_q3.pdf",
        page_number=4,
        text = "Revenue grew 6.1% YoY to Rs 63,973 crore. \n\n"* 10,
    )

    first_run = chunk_pages([page], chunk_size=150, chunk_overlap=30)
    second_run = chunk_pages([page], chunk_size=150, chunk_overlap=30)

    assert len(first_run) > 1
    assert [c.chunk_id for c in first_run] == [c.chunk_id for c in second_run]
    assert all(c.source_filename == "tcs_q3.pdf" for c in first_run)
    assert all(c.page_number ==4 for c in first_run)
    assert all(len(c.text) <= 150 for c in first_run)


def test_generate_chunk_id_changes_with_coodinates() -> None:
    id_a = generate_chunk_id("tcs_q3.pdf", page_number=1, chunk_index=0)
    id_b = generate_chunk_id("tcs_q3.pdf", page_number=1, chunk_index=1)
    id_c = generate_chunk_id("tcs_q3.pdf", page_number=2, chunk_index=0)

    assert len({id_a, id_b, id_c}) == 3