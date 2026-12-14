"""Centralized configuration for the RAG pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    database_url: str = "postgresql://rag:rag_password@localhost:5432/rag_db"
    rag_backend: Literal["pgvector", "memory"] = "pgvector"
    memory_index_path: Path = Path("data/memory_index.json")

    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    reranker_model: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"

    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2:7b"
    ollama_judge_model: str = "qwen2:7b"
    ollama_timeout_seconds: float = 300.0

    chunk_size: int = 600
    chunk_overlap: int = 120
    retrieval_top_k: int = 12
    rerank_top_k: int = 4
    rrf_k: int = 60
