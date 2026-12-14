"""Unit and integration tests for the RAG pipeline."""

from __future__ import annotations

from pathlib import Path

from rag_completo.chunker import chunk_pages, split_text_with_overlap
from rag_completo.llm import extract_citations
from rag_completo.metrics import mean_reciprocal_rank, recall_at_k, reciprocal_rank
from rag_completo.models import Chunk, PageDocument, RetrievedChunk
from rag_completo.store import InMemoryHybridStore, compute_rrf_score


def test_split_text_with_overlap_preserves_content_and_respects_size() -> None:
    text = (
        "First sentence about data security and AES-256 encryption. "
        "Second sentence about rotating master keys every ninety days. "
        "Third sentence about SOC 2 audits and immutable log retention. "
        "Fourth sentence about P1 incident response within fifteen minutes."
    )
    pieces = split_text_with_overlap(text, chunk_size=130, chunk_overlap=40)
    assert len(pieces) >= 2
    assert all(len(p) <= 130 for p in pieces)
    assert "AES-256" in pieces[0]
    assert "fifteen minutes" in pieces[-1]


def test_chunk_pages_attaches_metadata() -> None:
    pages = [
        PageDocument(
            doc_id="doc_test",
            source_file="doc_test.pdf",
            page_number=2,
            text="Short test passage to verify page citation metadata.",
        )
    ]
    chunks = chunk_pages(pages, chunk_size=200, chunk_overlap=40)
    assert len(chunks) == 1
    assert chunks[0].citation_label == "[doc_test p.2]"
    assert chunks[0].token_estimate >= 5


def test_rrf_fusion_boosts_items_ranked_high_in_both_lists() -> None:
    both = compute_rrf_score(vector_rank=1, lexical_rank=2, rrf_k=60)
    only_vec = compute_rrf_score(vector_rank=1, lexical_rank=None, rrf_k=60)
    assert both > only_vec


def test_in_memory_hybrid_store_combines_bm25_and_vectors(tmp_path: Path) -> None:
    store = InMemoryHybridStore(index_path=tmp_path / "idx.json")
    store.init_schema()
    chunks = [
        Chunk(
            doc_id="security",
            source_file="security.pdf",
            page_number=1,
            chunk_index=0,
            content="Customer Master Keys (CMKs) must rotate every 90 days via KMS.",
            token_estimate=14,
            embedding=[1.0, 0.0, 0.0],
        ),
        Chunk(
            doc_id="mlops",
            source_file="mlops.pdf",
            page_number=2,
            chunk_index=0,
            content="A PSI above 0.25 triggers an automatic retraining pipeline.",
            token_estimate=12,
            embedding=[0.0, 1.0, 0.0],
        ),
    ]
    store.upsert_chunks(chunks)
    assert store.count() == 2

    hits = store.hybrid_search("rotate CMK keys 90 days", [0.95, 0.05, 0.0], top_k=2)
    assert hits[0].doc_id == "security"
    assert hits[0].vector_rank == 1
    assert hits[0].lexical_rank == 1


def test_metrics_recall_at_k_and_mrr() -> None:
    retrieved = [
        RetrievedChunk("doc_a", "a.pdf", 1, 0, "irrelevant"),
        RetrievedChunk("doc_b", "b.pdf", 2, 0, "relevant"),
        RetrievedChunk("doc_c", "c.pdf", 1, 0, "irrelevant"),
    ]
    targets = [{"doc_id": "doc_b", "page": 2}]

    assert recall_at_k(retrieved, targets, k=1) == 0.0
    assert recall_at_k(retrieved, targets, k=2) == 1.0
    assert reciprocal_rank(retrieved, targets) == 0.5
    assert mean_reciprocal_rank([1.0, 0.5]) == 0.75


def test_extract_citations_deduplicates_preserving_order() -> None:
    text = (
        "CMKs rotate every 90 days [data_security_policy p.1] "
        "and the P1 SLA is 15 minutes [data_security_policy p.2]. "
        "Confirmed in [data_security_policy p.1]."
    )
    assert extract_citations(text) == [
        "[data_security_policy p.1]",
        "[data_security_policy p.2]",
    ]
