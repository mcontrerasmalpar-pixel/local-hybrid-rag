"""Reranking local con Cross-Encoder de SentenceTransformers."""

from __future__ import annotations

from dataclasses import replace

from sentence_transformers import CrossEncoder

from rag_completo.models import RetrievedChunk


class LocalReranker:
    """Reordena candidatos (query, chunk) usando atención cruzada."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self._model = CrossEncoder(model_name)

    def rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        top_k: int = 4,
    ) -> list[RetrievedChunk]:
        if not chunks:
            return []

        pairs = [(query, chunk.content) for chunk in chunks]
        scores = self._model.predict(pairs, show_progress_bar=False)

        scored_chunks = [
            replace(chunk, rerank_score=float(score))
            for chunk, score in zip(chunks, scores, strict=True)
        ]
        scored_chunks.sort(
            key=lambda c: c.rerank_score if c.rerank_score is not None else float("-inf"),
            reverse=True,
        )
        return scored_chunks[:top_k]
