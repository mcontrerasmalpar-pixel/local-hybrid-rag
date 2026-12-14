"""Chunking semántico/estructural con solapamiento (overlap) y metadatos."""

from __future__ import annotations

import re

from rag_completo.models import Chunk, PageDocument

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n{2,}")


def _estimate_tokens(text: str) -> int:
    """Estimación rápida de tokens (~1.3 tokens por palabra en español)."""
    return max(1, int(len(text.split()) * 1.3))


def split_text_with_overlap(
    text: str,
    chunk_size: int = 600,
    chunk_overlap: int = 120,
) -> list[str]:
    """Divide texto respetando límites de oraciones/párrafos con overlap configurable."""
    if chunk_size <= 0:
        raise ValueError("chunk_size debe ser mayor que 0")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap debe estar en [0, chunk_size)")

    normalized = text.strip()
    if not normalized:
        return []
    if len(normalized) <= chunk_size:
        return [normalized]

    units = [u.strip() for u in _SENTENCE_SPLIT_RE.split(normalized) if u.strip()]
    chunks: list[str] = []
    current_units: list[str] = []
    current_len = 0

    for unit in units:
        # Si una sola oración supera chunk_size, la partimos por palabras
        if len(unit) > chunk_size:
            if current_units:
                chunks.append(" ".join(current_units))
                current_units = []
                current_len = 0
            words = unit.split()
            buf: list[str] = []
            buf_len = 0
            for word in words:
                added = len(word) + (1 if buf else 0)
                if buf and buf_len + added > chunk_size:
                    chunks.append(" ".join(buf))
                    # Conservar cola de palabras como overlap
                    overlap_buf: list[str] = []
                    overlap_len = 0
                    for w in reversed(buf):
                        if overlap_len + len(w) + 1 > chunk_overlap:
                            break
                        overlap_buf.insert(0, w)
                        overlap_len += len(w) + 1
                    buf = overlap_buf
                    buf_len = len(" ".join(buf))
                buf.append(word)
                buf_len += added
            if buf:
                chunks.append(" ".join(buf))
            continue

        added_len = len(unit) + (1 if current_units else 0)
        if current_units and current_len + added_len > chunk_size:
            chunks.append(" ".join(current_units))

            # Construir overlap tomando las últimas oraciones que quepan en chunk_overlap
            overlap_units: list[str] = []
            overlap_len = 0
            for prev in reversed(current_units):
                prev_added = len(prev) + (1 if overlap_units else 0)
                if overlap_len + prev_added > chunk_overlap:
                    break
                overlap_units.insert(0, prev)
                overlap_len += prev_added

            current_units = overlap_units
            current_len = len(" ".join(current_units))

        current_units.append(unit)
        current_len = len(" ".join(current_units))

    if current_units:
        chunks.append(" ".join(current_units))

    return chunks


def chunk_pages(
    pages: list[PageDocument],
    chunk_size: int = 600,
    chunk_overlap: int = 120,
) -> list[Chunk]:
    """Convierte páginas de PDF en chunks con metadatos de citación."""
    chunks: list[Chunk] = []
    for page in pages:
        pieces = split_text_with_overlap(
            page.text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        for idx, piece in enumerate(pieces):
            chunks.append(
                Chunk(
                    doc_id=page.doc_id,
                    source_file=page.source_file,
                    page_number=page.page_number,
                    chunk_index=idx,
                    content=piece,
                    token_estimate=_estimate_tokens(piece),
                )
            )
    return chunks
