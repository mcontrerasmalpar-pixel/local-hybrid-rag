-- Inicialización de esquema para RAG híbrido (pgvector + FTS/BM25)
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
        to_tsvector('spanish', coalesce(content, ''))
    ) STORED,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (doc_id, page_number, chunk_index)
);

-- Índice HNSW para búsqueda vectorial aproximada por similitud coseno
CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw
    ON chunks USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- Índice GIN para búsqueda léxica (Full-Text Search / BM25-like)
CREATE INDEX IF NOT EXISTS idx_chunks_content_tsv_gin
    ON chunks USING gin (content_tsv);

CREATE INDEX IF NOT EXISTS idx_chunks_doc_id
    ON chunks (doc_id);
