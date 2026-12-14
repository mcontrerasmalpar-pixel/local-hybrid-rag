"""CLI de ingesta de PDFs -> chunking -> embeddings -> almacenamiento híbrido.

Uso:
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
    parser = argparse.ArgumentParser(description="Ingesta de PDFs en el almacén híbrido RAG.")
    parser.add_argument("--pdf-dir", type=Path, default=Path("data/pdfs"), help="Carpeta con PDFs.")
    parser.add_argument(
        "--backend",
        choices=["pgvector", "memory"],
        default=None,
        help="Sobrescribe RAG_BACKEND (pgvector o memory).",
    )
    parser.add_argument("--reset", action="store_true", help="Limpia el índice antes de ingestar.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = Settings()
    if args.backend:
        settings.rag_backend = args.backend

    console.print(f"[bold cyan]Ingestando PDFs desde:[/bold cyan] {args.pdf_dir}")
    console.print(f"[bold cyan]Backend:[/bold cyan] {settings.rag_backend}")
    console.print(f"[bold cyan]Modelo de embeddings:[/bold cyan] {settings.embedding_model}")

    pipeline = RAGPipeline(settings)
    stats = pipeline.ingest_directory(args.pdf_dir, reset=args.reset)

    console.print(
        f"[bold green]Ingesta completada:[/bold green] "
        f"{stats['pages']} páginas → {stats['chunks']} chunks indexados "
        f"(total en almacén: {stats['total_in_store']})."
    )


if __name__ == "__main__":
    main()
