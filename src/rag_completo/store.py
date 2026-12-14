"""Almacenamiento y búsqueda híbrida (BM25/FTS + Vectorial con Reciprocal Rank Fusion).

Incluye:
- PgVectorHybridStore: PostgreSQL 16 + pgvector (HNSW coseno) + FTS (tsvector/GIN) fusionados con RRF en SQL.
- InMemoryHybridStore: BM25Okapi + coseno NumPy + RRF persistido en JSON, ideal para pruebas y ejecución sin Docker.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Protocol

import numpy as np
import psycopg
from pgvector.psycopg import register_vector
from rank_bm25 import BM25Plus

from rag_completo.models import Chunk, RetrievedChunk

_TOKEN_RE = re.compile(r"[a-zA-Z0-9áéíóúÁÉÍÓÚñÑüÜ]+")


def tokenize_spanish(text: str) -> list[str]:
    """Tokenizador simple en minúsculas preservando caracteres del español."""
    return [tok.lower() for tok in _TOKEN_RE.findall(text)]


def compute_rrf_score(
    vector_rank: int | None,
    lexical_rank: int | None,
    rrf_k: int = 60,
) -> float:
    """Calcula Reciprocal Rank Fusion (RRF) para dos rankings 1-indexados."""
    score = 0.0
    if vector_rank is not None:
        score += 1.0 / (rrf_k + vector_rank)
    if lexical_rank is not None:
        score += 1.0 / (rrf_k + lexical_rank)
    return score


class HybridStore(Protocol):
    def init_schema(self) -> None: ...
    def clear(self) -> None: ...
    def upsert_chunks(self, chunks: list[Chunk]) -> int: ...
    def count(self) -> int: ...
    def hybrid_search(
        self,
        query: str,
        query_embedding: list[float],
        top_k: int = 12,
        rrf_k: int = 60,
    ) -> list[RetrievedChunk]: ...


class PgVectorHybridStore:
    """Backend principal en PostgreSQL + pgvector + FTS (BM25-like) con fusión RRF en SQL."""

    def __init__(self, database_url: str, vector_dim: int = 384) -> None:
        self.database_url = database_url
        self.vector_dim = vector_dim

    def _connect(self) -> psycopg.Connection:
        conn = psycopg.connect(self.database_url)
        register_vector(conn)
        return conn

    def init_schema(self) -> None:
        ddl = f"""
        CREATE EXTENSION IF NOT EXISTS vector;

        CREATE TABLE IF NOT EXISTS chunks (
            id BIGSERIAL PRIMARY KEY,
            doc_id TEXT NOT NULL,
            source_file TEXT NOT NULL,
            page_number INT NOT NULL,
            chunk_index INT NOT NULL,
            content TEXT NOT NULL,
            token_estimate INT NOT NULL DEFAULT 0,
            embedding vector({self.vector_dim}) NOT NULL,
            content_tsv tsvector GENERATED ALWAYS AS (
                to_tsvector('spanish', coalesce(content, ''))
            ) STORED,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            UNIQUE (doc_id, page_number, chunk_index)
        );

        CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw
            ON chunks USING hnsw (embedding vector_cosine_ops)
            WITH (m = 16, ef_construction = 64);

        CREATE INDEX IF NOT EXISTS idx_chunks_content_tsv_gin
            ON chunks USING gin (content_tsv);
        """
        with psycopg.connect(self.database_url, autocommit=True) as conn:
            conn.execute(ddl)

    def clear(self) -> None:
        with self._connect() as conn:
            conn.execute("TRUNCATE TABLE chunks RESTART IDENTITY;")
            conn.commit()

    def upsert_chunks(self, chunks: list[Chunk]) -> int:
        if not chunks:
            return 0
        sql = """
        INSERT INTO chunks (doc_id, source_file, page_number, chunk_index, content, token_estimate, embedding)
        VALUES (%s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (doc_id, page_number, chunk_index)
        DO UPDATE SET
            source_file = EXCLUDED.source_file,
            content = EXCLUDED.content,
            token_estimate = EXCLUDED.token_estimate,
            embedding = EXCLUDED.embedding;
        """
        with self._connect() as conn:
            with conn.cursor() as cur:
                for chunk in chunks:
                    if chunk.embedding is None:
                        raise ValueError("Cada chunk debe tener embedding antes de insertarse.")
                    cur.execute(
                        sql,
                        (
                            chunk.doc_id,
                            chunk.source_file,
                            chunk.page_number,
                            chunk.chunk_index,
                            chunk.content,
                            chunk.token_estimate,
                            np.array(chunk.embedding, dtype=np.float32),
                        ),
                    )
            conn.commit()
        return len(chunks)

    def count(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) FROM chunks;").fetchone()
            return int(row[0]) if row else 0

    def hybrid_search(
        self,
        query: str,
        query_embedding: list[float],
        top_k: int = 12,
        rrf_k: int = 60,
    ) -> list[RetrievedChunk]:
        candidate_k = max(top_k * 2, 20)
        sql = """
        WITH vector_search AS (
            SELECT
                id,
                ROW_NUMBER() OVER (ORDER BY embedding <=> %s::vector) AS vec_rank
            FROM chunks
            ORDER BY embedding <=> %s::vector
            LIMIT %s
        ),
        lexical_search AS (
            SELECT
                id,
                ROW_NUMBER() OVER (
                    ORDER BY ts_rank_cd(content_tsv, websearch_to_tsquery('spanish', %s)) DESC
                ) AS lex_rank
            FROM chunks
            WHERE content_tsv @@ websearch_to_tsquery('spanish', %s)
            ORDER BY ts_rank_cd(content_tsv, websearch_to_tsquery('spanish', %s)) DESC
            LIMIT %s
        ),
        fused AS (
            SELECT
                COALESCE(v.id, l.id) AS id,
                v.vec_rank,
                l.lex_rank,
                COALESCE(1.0 / (%s + v.vec_rank), 0.0)
                    + COALESCE(1.0 / (%s + l.lex_rank), 0.0) AS rrf_score
            FROM vector_search v
            FULL OUTER JOIN lexical_search l ON v.id = l.id
        )
        SELECT
            c.doc_id,
            c.source_file,
            c.page_number,
            c.chunk_index,
            c.content,
            f.rrf_score,
            f.vec_rank,
            f.lex_rank
        FROM fused f
        JOIN chunks c ON c.id = f.id
        ORDER BY f.rrf_score DESC
        LIMIT %s;
        """
        vec = np.array(query_embedding, dtype=np.float32)
        with self._connect() as conn:
            rows = conn.execute(
                sql,
                (vec, vec, candidate_k, query, query, query, candidate_k, rrf_k, rrf_k, top_k),
            ).fetchall()

        return [
            RetrievedChunk(
                doc_id=row[0],
                source_file=row[1],
                page_number=int(row[2]),
                chunk_index=int(row[3]),
                content=row[4],
                rrf_score=float(row[5]),
                vector_rank=int(row[6]) if row[6] is not None else None,
                lexical_rank=int(row[7]) if row[7] is not None else None,
            )
            for row in rows
        ]


class InMemoryHybridStore:
    """Backend híbrido local (BM25Okapi + coseno NumPy + RRF) persistido en JSON."""

    def __init__(self, index_path: Path | None = None) -> None:
        self.index_path = index_path
        self._chunks: list[Chunk] = []
        self._embeddings: np.ndarray | None = None
        self._bm25: BM25Plus | None = None
        if self.index_path and self.index_path.exists():
            self._load()

    def init_schema(self) -> None:
        if self.index_path:
            self.index_path.parent.mkdir(parents=True, exist_ok=True)

    def clear(self) -> None:
        self._chunks = []
        self._embeddings = None
        self._bm25 = None
        if self.index_path and self.index_path.exists():
            self.index_path.unlink()

    def _rebuild_indices(self) -> None:
        if not self._chunks:
            self._embeddings = None
            self._bm25 = None
            return
        matrix = np.array([c.embedding for c in self._chunks], dtype=np.float32)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        self._embeddings = matrix / norms
        tokenized_corpus = [tokenize_spanish(c.content) for c in self._chunks]
        self._bm25 = BM25Plus(tokenized_corpus)

    def _save(self) -> None:
        if not self.index_path:
            return
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        payload = [
            {
                "doc_id": c.doc_id,
                "source_file": c.source_file,
                "page_number": c.page_number,
                "chunk_index": c.chunk_index,
                "content": c.content,
                "token_estimate": c.token_estimate,
                "embedding": c.embedding,
            }
            for c in self._chunks
        ]
        self.index_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    def _load(self) -> None:
        if not self.index_path or not self.index_path.exists():
            return
        raw = json.loads(self.index_path.read_text(encoding="utf-8"))
        self._chunks = [
            Chunk(
                doc_id=item["doc_id"],
                source_file=item["source_file"],
                page_number=int(item["page_number"]),
                chunk_index=int(item["chunk_index"]),
                content=item["content"],
                token_estimate=int(item["token_estimate"]),
                embedding=item["embedding"],
            )
            for item in raw
        ]
        self._rebuild_indices()

    def upsert_chunks(self, chunks: list[Chunk]) -> int:
        if not chunks:
            return 0
        existing_by_key = {
            (c.doc_id, c.page_number, c.chunk_index): idx
            for idx, c in enumerate(self._chunks)
        }
        for chunk in chunks:
            if chunk.embedding is None:
                raise ValueError("Cada chunk debe tener embedding antes de insertarse.")
            key = (chunk.doc_id, chunk.page_number, chunk.chunk_index)
            if key in existing_by_key:
                self._chunks[existing_by_key[key]] = chunk
            else:
                existing_by_key[key] = len(self._chunks)
                self._chunks.append(chunk)

        self._rebuild_indices()
        self._save()
        return len(chunks)

    def count(self) -> int:
        return len(self._chunks)

    def hybrid_search(
        self,
        query: str,
        query_embedding: list[float],
        top_k: int = 12,
        rrf_k: int = 60,
    ) -> list[RetrievedChunk]:
        if not self._chunks or self._embeddings is None or self._bm25 is None:
            return []

        candidate_k = min(max(top_k * 2, 20), len(self._chunks))

        # 1. Búsqueda vectorial por similitud coseno
        q_vec = np.array(query_embedding, dtype=np.float32)
        q_norm = np.linalg.norm(q_vec)
        if q_norm > 0:
            q_vec = q_vec / q_norm
        cos_scores = self._embeddings @ q_vec
        vec_order = np.argsort(-cos_scores)[:candidate_k]
        vec_ranks = {int(idx): rank for rank, idx in enumerate(vec_order, start=1)}

        # 2. Búsqueda léxica BM25Okapi
        query_tokens = tokenize_spanish(query)
        bm25_scores = self._bm25.get_scores(query_tokens) if query_tokens else np.zeros(len(self._chunks))
        bm25_order = [int(i) for i in np.argsort(-bm25_scores)[:candidate_k] if bm25_scores[i] > 0]
        lex_ranks = {idx: rank for rank, idx in enumerate(bm25_order, start=1)}

        # 3. Fusión Reciprocal Rank Fusion (RRF)
        candidate_indices = set(vec_ranks.keys()) | set(lex_ranks.keys())
        scored: list[tuple[float, int]] = []
        for idx in candidate_indices:
            rrf = compute_rrf_score(vec_ranks.get(idx), lex_ranks.get(idx), rrf_k=rrf_k)
            scored.append((rrf, idx))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        results: list[RetrievedChunk] = []
        for rrf_score, idx in scored[:top_k]:
            c = self._chunks[idx]
            results.append(
                RetrievedChunk(
                    doc_id=c.doc_id,
                    source_file=c.source_file,
                    page_number=c.page_number,
                    chunk_index=c.chunk_index,
                    content=c.content,
                    rrf_score=rrf_score,
                    vector_rank=vec_ranks.get(idx),
                    lexical_rank=lex_ranks.get(idx),
                )
            )
        return results
