"""CLI for PDF ingestion: extract -> chunk -> embed -> upsert into hybrid store.

Usage:
    uv run python scripts/ingest.py --pdf-dir data/pdfs --reset
    uv run python scripts/ingest.py --backend memory --reset
"""

from __future__ import annotations

import argparse
from pathlib import Path

from rich.console import Console

from rag_completo.config import Settings
from rag_completo.pipeline import RAGPipeline

console = Console()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ingest PDFs into the hybrid RAG store.")
    parser.add_argument("--pdf-dir", type=Path, default=Path("data/pdfs"), help="Directory containing PDFs.")
    parser.add_argument(
        "--backend",
        choices=["pgvector", "memory"],
        default=None,
        help="Override RAG_BACKEND (pgvector or memory).",
    )
    parser.add_argument("--reset", action="store_true", help="Clear existing index before ingesting.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = Settings()
    if args.backend:
        settings.rag_backend = args.backend

    console.print(f"[bold cyan]Ingesting PDFs from:[/bold cyan] {args.pdf_dir}")
    console.print(f"[bold cyan]Backend:[/bold cyan] {settings.rag_backend}")
    console.print(f"[bold cyan]Embedding model:[/bold cyan] {settings.embedding_model}")

    pipeline = RAGPipeline(settings)
    stats = pipeline.ingest_directory(args.pdf_dir, reset=args.reset)

    console.print(
        f"[bold green]Ingestion complete:[/bold green] "
        f"{stats['pages']} pages -> {stats['chunks']} chunks indexed "
        f"(total in store: {stats['total_in_store']})."
    )


if __name__ == "__main__":
    main()
