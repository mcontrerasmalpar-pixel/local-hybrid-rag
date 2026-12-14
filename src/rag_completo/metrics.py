"""Métricas de recuperación para RAG: Recall@k y MRR (Mean Reciprocal Rank)."""

from __future__ import annotations

from collections.abc import Sequence

from rag_completo.models import RetrievedChunk


def _chunk_matches_target(
    chunk: RetrievedChunk,
    relevant_pages: Sequence[dict[str, object]],
) -> bool:
    for target in relevant_pages:
        if chunk.doc_id == target["doc_id"] and chunk.page_number == int(target["page"]):
            return True
    return False


def recall_at_k(
    retrieved: Sequence[RetrievedChunk],
    relevant_pages: Sequence[dict[str, object]],
    k: int,
) -> float:
    """Proporción de páginas relevantes únicas recuperadas dentro del top-k."""
    if not relevant_pages:
        return 1.0
    if k <= 0:
        return 0.0

    expected_keys = {(str(t["doc_id"]), int(t["page"])) for t in relevant_pages}
    found_keys = {(c.doc_id, c.page_number) for c in retrieved[:k]}
    hits = expected_keys & found_keys
    return len(hits) / len(expected_keys)


def reciprocal_rank(
    retrieved: Sequence[RetrievedChunk],
    relevant_pages: Sequence[dict[str, object]],
    k: int | None = None,
) -> float:
    """Reciprocal Rank (1/rank) del primer chunk relevante encontrado."""
    if not relevant_pages:
        return 0.0
    candidates = retrieved if k is None else retrieved[:k]
    for idx, chunk in enumerate(candidates, start=1):
        if _chunk_matches_target(chunk, relevant_pages):
            return 1.0 / idx
    return 0.0


def mean_reciprocal_rank(rr_scores: Sequence[float]) -> float:
    """Promedio de Reciprocal Rank sobre un conjunto de consultas."""
    if not rr_scores:
        return 0.0
    return sum(rr_scores) / len(rr_scores)
