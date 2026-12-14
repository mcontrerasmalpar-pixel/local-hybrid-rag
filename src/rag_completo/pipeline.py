"""Orquestador principal del pipeline RAG."""

from __future__ import annotations

from pathlib import Path

from rag_completo.chunker import chunk_pages
from rag_completo.config import Settings
from rag_completo.embeddings import LocalEmbedder
from rag_completo.llm import OllamaClient, extract_citations
from rag_completo.models import RAGResponse, RetrievedChunk
from rag_completo.pdf_loader import load_pdfs_from_dir
from rag_completo.reranker import LocalReranker
from rag_completo.store import HybridStore, InMemoryHybridStore, PgVectorHybridStore


def build_store(settings: Settings, vector_dim: int = 384) -> HybridStore:
    """Instancia el backend configurado (pgvector o memory)."""
    if settings.rag_backend == "pgvector":
        return PgVectorHybridStore(
            database_url=settings.database_url,
            vector_dim=vector_dim,
        )
    return InMemoryHybridStore(index_path=settings.memory_index_path)


class RAGPipeline:
    """Pipeline completo: Ingesta -> Híbrido (BM25 + Vectorial) -> Rerank -> Generación con citas."""

    def __init__(
        self,
        settings: Settings,
        embedder: LocalEmbedder | None = None,
        store: HybridStore | None = None,
        reranker: LocalReranker | None = None,
        llm: OllamaClient | None = None,
    ) -> None:
        self.settings = settings
        self.embedder = embedder or LocalEmbedder(settings.embedding_model)
        self.store = store or build_store(settings, vector_dim=self.embedder.dimension)
        self.reranker = reranker
        self.llm = llm or OllamaClient(
            base_url=settings.ollama_base_url,
            model=settings.ollama_model,
            judge_model=settings.ollama_judge_model,
            timeout_seconds=settings.ollama_timeout_seconds,
        )

    def _get_reranker(self) -> LocalReranker:
        if self.reranker is None:
            self.reranker = LocalReranker(self.settings.reranker_model)
        return self.reranker

    def ingest_directory(self, pdf_dir: Path, reset: bool = False) -> dict[str, int]:
        """Ingesta todos los PDFs de un directorio: extracción -> chunking -> embeddings -> store."""
        self.store.init_schema()
        if reset:
            self.store.clear()

        pages = load_pdfs_from_dir(pdf_dir)
        chunks = chunk_pages(
            pages,
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )
        embeddings = self.embedder.embed_texts([c.content for c in chunks])
        for chunk, emb in zip(chunks, embeddings, strict=True):
            chunk.embedding = emb

        inserted = self.store.upsert_chunks(chunks)
        return {
            "pages": len(pages),
            "chunks": inserted,
            "total_in_store": self.store.count(),
        }

    def retrieve(
        self,
        question: str,
        retrieval_top_k: int | None = None,
        rerank_top_k: int | None = None,
    ) -> tuple[list[RetrievedChunk], list[RetrievedChunk]]:
        """Ejecuta búsqueda híbrida (BM25 + vectorial + RRF) y luego reranking Cross-Encoder."""
        top_k = retrieval_top_k or self.settings.retrieval_top_k
        final_k = rerank_top_k or self.settings.rerank_top_k

        q_emb = self.embedder.embed_query(question)
        retrieved = self.store.hybrid_search(
            query=question,
            query_embedding=q_emb,
            top_k=top_k,
            rrf_k=self.settings.rrf_k,
        )
        reranked = self._get_reranker().rerank(question, retrieved, top_k=final_k)
        return retrieved, reranked

    def answer(
        self,
        question: str,
        retrieval_top_k: int | None = None,
        rerank_top_k: int | None = None,
    ) -> RAGResponse:
        """Ejecuta el flujo RAG completo y retorna respuesta con citas verificables."""
        retrieved, reranked = self.retrieve(
            question,
            retrieval_top_k=retrieval_top_k,
            rerank_top_k=rerank_top_k,
        )
        answer_text = self.llm.generate_grounded_answer(question, reranked)
        citations = extract_citations(answer_text)
        return RAGResponse(
            question=question,
            answer=answer_text,
            retrieved_chunks=retrieved,
            reranked_chunks=reranked,
            citations_found=citations,
        )
