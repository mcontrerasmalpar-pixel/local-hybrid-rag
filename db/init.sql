-- Database schema initialization for hybrid RAG (pgvector + FTS/BM25)
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS chunks (
    id BIGSERIAL PRIMARY KEY,
    doc_id TEXT NOT NULL,
    source_file TEXT NOT NULL,
    page_number INT NOT NULL,
    chunk_index INT NOT NULL,
    content TEXT NOT NULL,
    token_estimate INT NOT NULL DEFAULT 0,
    embedding vector(384) NOT NULL,
    content_tsv tsvector GENERATED ALWAYS AS (
        to_tsvector('english', coalesce(content, ''))
    ) STORED,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (doc_id, page_number, chunk_index)
);

-- HNSW index for approximate nearest neighbor search using cosine distance
CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw
    ON chunks USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- GIN index for lexical Full-Text Search (BM25-like ranking)
CREATE INDEX IF NOT EXISTS idx_chunks_content_tsv_gin
    ON chunks USING gin (content_tsv);

CREATE INDEX IF NOT EXISTS idx_chunks_doc_id
    ON chunks (doc_id);
