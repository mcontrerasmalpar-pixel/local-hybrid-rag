"""Script de evaluación end-to-end sobre 10 preguntas: Recall@k, MRR y Faithfulness (AI-as-Judge).

Uso:
    uv run python scripts/evaluate.py --dataset data/eval_questions.json --k 3
    uv run python scripts/evaluate.py --backend memory --k 3
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rich.console import Console
from rich.markup import escape
from rich.table import Table

from rag_completo.config import Settings
from rag_completo.metrics import mean_reciprocal_rank, recall_at_k, reciprocal_rank
from rag_completo.pipeline import RAGPipeline

console = Console()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evalúa Recall@k, MRR y Faithfulness (AI-as-Judge).")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/eval_questions.json"),
        help="Ruta al JSON de preguntas de evaluación.",
    )
    parser.add_argument("--k", type=int, default=3, help="Valor de k para Recall@k.")
    parser.add_argument(
        "--backend",
        choices=["pgvector", "memory"],
        default=None,
        help="Sobrescribe RAG_BACKEND (pgvector o memory).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("eval_report.json"),
        help="Archivo JSON de salida con el reporte detallado.",
    )
    parser.add_argument(
        "--skip-judge",
        action="store_true",
        help="Evalúa solo retrieval (Recall@k y MRR) sin invocar Ollama.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = Settings()
    if args.backend:
        settings.rag_backend = args.backend

    questions: list[dict] = json.loads(args.dataset.read_text(encoding="utf-8"))
    pipeline = RAGPipeline(settings)

    rows: list[dict] = []
    pre_recalls: list[float] = []
    post_recalls: list[float] = []
    pre_rrs: list[float] = []
    post_rrs: list[float] = []
    faithfulness_scores: list[float] = []

    console.print(
        f"[bold cyan]Evaluando {len(questions)} preguntas[/bold cyan] "
        f"(backend={settings.rag_backend}, k={args.k}, judge={settings.ollama_judge_model})"
    )

    for item in questions:
        qid = item["id"]
        question = item["question"]
        relevant_pages = item["relevant_pages"]

        retrieved, reranked = pipeline.retrieve(
            question,
            retrieval_top_k=max(settings.retrieval_top_k, args.k),
            rerank_top_k=max(settings.rerank_top_k, args.k),
        )

        rec_pre = recall_at_k(retrieved, relevant_pages, k=args.k)
        rec_post = recall_at_k(reranked, relevant_pages, k=args.k)
        rr_pre = reciprocal_rank(retrieved, relevant_pages)
        rr_post = reciprocal_rank(reranked, relevant_pages)

        pre_recalls.append(rec_pre)
        post_recalls.append(rec_post)
        pre_rrs.append(rr_pre)
        post_rrs.append(rr_post)

        answer = ""
        citations: list[str] = []
        judge_payload: dict | None = None

        if not args.skip_judge:
            answer = pipeline.llm.generate_grounded_answer(question, reranked[: settings.rerank_top_k])
            from rag_completo.llm import extract_citations

            citations = extract_citations(answer)
            judge = pipeline.llm.judge_faithfulness(question, answer, reranked[: settings.rerank_top_k])
            faithfulness_scores.append(judge.faithfulness_score)
            judge_payload = {
                "faithfulness_score": judge.faithfulness_score,
                "supported_claims": judge.supported_claims,
                "unsupported_claims": judge.unsupported_claims,
                "reasoning": judge.reasoning,
            }

        rows.append(
            {
                "id": qid,
                "category": item.get("category", "general"),
                "question": question,
                "relevant_pages": relevant_pages,
                f"recall@{args.k}_hybrid": round(rec_pre, 4),
                f"recall@{args.k}_rerank": round(rec_post, 4),
                "rr_hybrid": round(rr_pre, 4),
                "rr_rerank": round(rr_post, 4),
                "top_reranked_sources": [c.citation_label for c in reranked[: args.k]],
                "answer": answer,
                "citations": citations,
                "judge": judge_payload,
            }
        )

    summary = {
        "num_questions": len(questions),
        "backend": settings.rag_backend,
        "k": args.k,
        f"mean_recall@{args.k}_hybrid": round(sum(pre_recalls) / max(1, len(pre_recalls)), 4),
        f"mean_recall@{args.k}_rerank": round(sum(post_recalls) / max(1, len(post_recalls)), 4),
        "mrr_hybrid": round(mean_reciprocal_rank(pre_rrs), 4),
        "mrr_rerank": round(mean_reciprocal_rank(post_rrs), 4),
        "mean_faithfulness": (
            round(sum(faithfulness_scores) / len(faithfulness_scores), 4)
            if faithfulness_scores
            else None
        ),
    }

    report = {"summary": summary, "results": rows}
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    # Tabla de resultados por pregunta
    table = Table(title=f"Resultados de Evaluación RAG ({len(questions)} preguntas)")
    table.add_column("ID")
    table.add_column("Cat.")
    table.add_column(f"R@{args.k} Híb.", justify="right")
    table.add_column(f"R@{args.k} Rerank", justify="right")
    table.add_column("RR Híb.", justify="right")
    table.add_column("RR Rerank", justify="right")
    table.add_column("Faithfulness", justify="right")
    table.add_column("Citas")

    for r in rows:
        faith_str = f"{r['judge']['faithfulness_score']:.2f}" if r["judge"] else "N/A"
        table.add_row(
            r["id"],
            r["category"],
            f"{r[f'recall@{args.k}_hybrid']:.2f}",
            f"{r[f'recall@{args.k}_rerank']:.2f}",
            f"{r['rr_hybrid']:.2f}",
            f"{r['rr_rerank']:.2f}",
            faith_str,
            escape(", ".join(r["citations"])) if r["citations"] else "-",
        )

    console.print(table)
    console.print("\n[bold green]Resumen Global:[/bold green]")
    console.print_json(data=summary)
    console.print(f"\nReporte detallado guardado en [bold]{args.output}[/bold].")


if __name__ == "__main__":
    main()
