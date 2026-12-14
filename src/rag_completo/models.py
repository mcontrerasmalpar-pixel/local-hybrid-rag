"""Core data models for the RAG pipeline and evaluation."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True)
class PageDocument:
    doc_id: str
    source_file: str
    page_number: int
    text: str


@dataclass(slots=True)
class Chunk:
    doc_id: str
    source_file: str
    page_number: int
    chunk_index: int
    content: str
    token_estimate: int
    embedding: list[float] | None = None

    @property
    def citation_label(self) -> str:
        return f"[{self.doc_id} p.{self.page_number}]"


@dataclass(slots=True)
class RetrievedChunk:
    doc_id: str
    source_file: str
    page_number: int
    chunk_index: int
    content: str
    rrf_score: float = 0.0
    vector_rank: int | None = None
    lexical_rank: int | None = None
    rerank_score: float | None = None

    @property
    def citation_label(self) -> str:
        return f"[{self.doc_id} p.{self.page_number}]"


@dataclass(slots=True)
class RAGResponse:
    question: str
    answer: str
    retrieved_chunks: list[RetrievedChunk]
    reranked_chunks: list[RetrievedChunk]
    citations_found: list[str] = field(default_factory=list)


@dataclass(slots=True)
class JudgeResult:
    faithfulness_score: float
    supported_claims: list[str]
    unsupported_claims: list[str]
    reasoning: str
    raw_response: str = ""
