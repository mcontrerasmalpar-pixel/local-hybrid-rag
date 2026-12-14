"""CLI de consulta RAG con búsqueda híbrida, reranking y citas verificables.

Uso:
    uv run python scripts/query.py "¿Cada cuántos días se rotan las claves CMK?"
    uv run python scripts/query.py --backend memory "¿Cuál es el límite de rate limiting?"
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
    parser = argparse.ArgumentParser(description="Ejecuta una consulta sobre el pipeline RAG.")
    parser.add_argument("question", type=str, help="Pregunta en lenguaje natural.")
    parser.add_argument(
        "--backend",
        choices=["pgvector", "memory"],
        default=None,
        help="Sobrescribe RAG_BACKEND (pgvector o memory).",
    )
    parser.add_argument("--top-k", type=int, default=None, help="Número de candidatos tras rerank.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = Settings()
    if args.backend:
        settings.rag_backend = args.backend

    pipeline = RAGPipeline(settings)
    response = pipeline.answer(args.question, rerank_top_k=args.top_k)

    console.print(Panel(escape(response.answer), title="Respuesta RAG (con citas)", border_style="green"))

    if response.citations_found:
        console.print(f"[bold]Citas detectadas:[/bold] {escape(', '.join(response.citations_found))}\n")
    else:
        console.print("[yellow]Advertencia: no se detectaron citas en formato \\[doc_id p.X].[/yellow]\n")

    table = Table(title="Evidencia final tras Cross-Encoder Rerank")
    table.add_column("#", justify="right")
    table.add_column("Fuente")
    table.add_column("RRF", justify="right")
    table.add_column("Rerank", justify="right")
    table.add_column("Extracto")

    for idx, chunk in enumerate(response.reranked_chunks, start=1):
        snippet = chunk.content[:140].replace("\n", " ") + ("..." if len(chunk.content) > 140 else "")
        rerank_str = f"{chunk.rerank_score:.3f}" if chunk.rerank_score is not None else "-"
        table.add_row(str(idx), escape(chunk.citation_label), f"{chunk.rrf_score:.4f}", rerank_str, escape(snippet))

    console.print(table)


if __name__ == "__main__":
    main()
