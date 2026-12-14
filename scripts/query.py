"""CLI for RAG queries with hybrid search, Cross-Encoder reranking, and inline citations.

Usage:
    uv run python scripts/query.py "How often must CMKs be rotated?"
    uv run python scripts/query.py --backend memory "What is the default API Gateway rate limit?"
"""

from __future__ import annotations

import argparse

from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

from rag_completo.config import Settings
from rag_completo.pipeline import RAGPipeline

console = Console()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a query against the RAG pipeline.")
    parser.add_argument("question", type=str, help="Natural language question.")
    parser.add_argument(
        "--backend",
        choices=["pgvector", "memory"],
        default=None,
        help="Override RAG_BACKEND (pgvector or memory).",
    )
    parser.add_argument("--top-k", type=int, default=None, help="Number of chunks after reranking.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = Settings()
    if args.backend:
        settings.rag_backend = args.backend

    pipeline = RAGPipeline(settings)
    response = pipeline.answer(args.question, rerank_top_k=args.top_k)

    console.print(Panel(escape(response.answer), title="RAG Answer (with citations)", border_style="green"))

    if response.citations_found:
        console.print(f"[bold]Detected citations:[/bold] {escape(', '.join(response.citations_found))}\n")
    else:
        console.print("[yellow]Warning: no citations in \\[doc_id p.X] format were detected.[/yellow]\n")

    table = Table(title="Final Evidence After Cross-Encoder Reranking")
    table.add_column("#", justify="right")
    table.add_column("Source")
    table.add_column("RRF", justify="right")
    table.add_column("Rerank", justify="right")
    table.add_column("Snippet")

    for idx, chunk in enumerate(response.reranked_chunks, start=1):
        snippet = chunk.content[:140].replace("\n", " ") + ("..." if len(chunk.content) > 140 else "")
        rerank_str = f"{chunk.rerank_score:.3f}" if chunk.rerank_score is not None else "-"
        table.add_row(str(idx), escape(chunk.citation_label), f"{chunk.rrf_score:.4f}", rerank_str, escape(snippet))

    console.print(table)


if __name__ == "__main__":
    main()
