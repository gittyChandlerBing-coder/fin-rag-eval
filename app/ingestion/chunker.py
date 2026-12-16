import hashlib
import logging
import uuid

from app.ingestion.schemas import DocumentChunk, ParsedPage

logger = logging.getLogger(__name__)

SEPARATORS : tuple[str, ...] = ("\n\n","\n",".",","," ")


def generate_chunk_id(source_filename: str, page_number: int, chunk_index: int) -> str:
    """Create a deterministic, Qdrant-compatible UUID from chunk coordinates."""
    raw_key = f"{source_filename}::page_{page_number}::chunk_{chunk_index}"
    digest = hashlib.sha256(raw_key.encode("utf-8")).digest()
    return str(uuid.UUID(bytes=digest[:16]))


def _split_into_pieces(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Recursively break text into pieces that each fit within chunk_size"""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    for sep in SEPARATORS:
        if sep in cleaned:
            raw_parts = cleaned.split(sep)
            pieces: list[str] = []
            for idx, part in enumerate(raw_parts):
                piece = f"{part}." if sep ==". " and idx < len(raw_parts) - 1 else part
                piece = piece.strip()
                if not piece:
                    continue
                if len(piece) <= chunk_size:
                    pieces.append(piece)
                else:
                    pieces.extend(_split_into_pieces(piece, chunk_size, chunk_overlap))
            return pieces

    #Fallback for unbroken test(e.g., long urls or IDs without spaces)
    step = chunk_size - chunk_overlap
    return [
        cleaned[i : i + chunk_size].strip()
        for i in range(0, len(cleaned), step)
        if cleaned[i: i + chunk_size].strip()
    ]

def _merge_pieces(pieces: list[str], chunk_size: int, chunk_overlap: int) -> list[str]:
    """Pack small pieces into chunks up to chunk_size while preserving overlap."""
    chunks: list[str] = []
    current = ""

    for piece in pieces:
        if not current:
            current = piece
            continue

        candidate = f"{current}\n{piece}"
        if len(candidate) <= chunk_size:
            current = candidate
        else: 
            chunks.append(current)
            if chunk_overlap > 0:
                tail = current[-chunk_overlap:].strip()
                if " " in tail and len(current) > chunk_overlap:
                    tail = tail.split(" ", 1)[1].strip()
                with_overlap = f"{tail}\n{piece}" if tail else piece
                current = with_overlap if len(with_overlap) <= chunk_size else piece
            else:
                current = piece

    if current:
        chunks.append(current)
    return chunks

def chunk_pages(
        pages: list[ParsedPage],
        chunk_size: int = 500,
        chunk_overlap: int = 75,
) -> list[DocumentChunk]:
    """Coverted parsed PDF pages into deterministic, citation-ready DocumentChunks"""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size")

    all_chunks: list[DocumentChunk] = []

    for page in pages:
        pieces = _split_into_pieces(page.text, chunk_size, chunk_overlap)
        chunk_texts = _merge_pieces(pieces, chunk_size, chunk_overlap)

        for chunk_index, text in enumerate(chunk_texts):
            chunk_id = generate_chunk_id(
                source_filename=page.source_filename,
                page_number=page.page_number,
                chunk_index=chunk_index,
            )
            all_chunks.append(
                DocumentChunk(
                    chunk_id = chunk_id, 
                    source_filename= page.source_filename,
                    page_number=page.page_number,
                    chunk_index=chunk_index,
                    text = text,
                )
            )

    logger.info("Created %d chunks from %d pages", len(all_chunks), len(pages))
    return all_chunks
