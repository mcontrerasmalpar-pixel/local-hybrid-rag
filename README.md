# Full Local RAG Pipeline (PostgreSQL + pgvector + BM25/FTS + Cross-Encoder + Ollama)

An end-to-end, **100% local Retrieval-Augmented Generation (RAG)** pipeline built with production engineering practices:

```
PDFs ─▶ Page-level extraction (pypdf)
     ─▶ Sentence-aware chunking with overlap & citation metadata
     ─▶ Local embeddings (SentenceTransformers)
     ─▶ Hybrid Store: pgvector (HNSW cosine) + FTS/BM25 (GIN) fused via RRF
     ─▶ Local Cross-Encoder reranking
     ─▶ Grounded generation with verifiable inline citations [doc_id p.X] (Ollama)
     ─▶ Automated evaluation: Recall@k, MRR, and AI-as-Judge Faithfulness
```

---

## Requirements

- **Python 3.11–3.13** and [`uv`](https://docs.astral.sh/uv/)
- **Docker Desktop** (for PostgreSQL 16 + `pgvector`)
- **Ollama** with a local model installed (default: `qwen2:7b`)

---

## Quick Start

### 1. Install dependencies

```powershell
uv sync --extra dev --python 3.12
Copy-Item .env.example .env
```

### 2. Generate sample PDFs and the 10-question evaluation dataset

```powershell
uv run python scripts/generate_sample_pdfs.py
```

This creates 4 realistic multi-page technical PDFs in `data/pdfs/` and the golden evaluation dataset in `data/eval_questions.json`.

### 3. Start PostgreSQL + pgvector (Docker)

```powershell
docker compose up -d
```

> **Dockerless mode (`--backend memory`):** if Docker is not running, every CLI script supports `--backend memory` (uses `BM25Plus` + NumPy cosine similarity + RRF behind the same `HybridStore` interface).

### 4. Ingest PDFs

```powershell
# With PostgreSQL + pgvector
uv run python scripts/ingest.py --pdf-dir data/pdfs --reset

# Or local in-memory mode without Docker
uv run python scripts/ingest.py --pdf-dir data/pdfs --backend memory --reset
```

### 5. Run a grounded query with citations

```powershell
uv run python scripts/query.py "How often must Customer Master Keys (CMKs) and application secrets be rotated?"
```

### 6. Run automated evaluation (Recall@k, MRR, and AI-as-Judge Faithfulness)

```powershell
uv run python scripts/evaluate.py --dataset data/eval_questions.json --k 3
```

Prints a per-question comparison table (pre-rerank vs. post-rerank) and saves the full JSON report to `eval_report.json`.

---

## Running Tests

```powershell
uv run pytest -v
```

---

## Diagnosing the 3 Typical RAG Failure Modes

1. **Poor chunking:**
   > *"If the right answer exists in the source document but arrives cut in half or diluted with unrelated sections, the bottleneck is chunking: I tune chunk size and overlap around structural boundaries (headings and paragraphs) before touching the LLM."*

2. **Irrelevant retrieval:**
   > *"If the relevant chunk never makes it into the top-k (low Recall@k or MRR), it is a retrieval problem: I combine lexical search (BM25/FTS) with vector search via RRF to capture both exact terms and semantics, then apply a Cross-Encoder reranker to promote the best evidence to the top."*

3. **Hallucination:**
   > *"If the right chunk is present in the context yet the model fabricates figures or unsupported claims (low AI-as-Judge Faithfulness), it is a generation problem: I tighten the prompt with explicit abstention rules, enforce per-claim inline citations (`[doc_id p.X]`), set temperature to 0, and gate releases with automated faithfulness checks."*

---

## License

Licensed under the **Apache License 2.0**. See [LICENSE](LICENSE) for details.
