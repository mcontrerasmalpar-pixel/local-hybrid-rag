# RAG Completo (100% Local: PostgreSQL + pgvector + BM25/FTS + Cross-Encoder + Ollama)

Pipeline completo de **Retrieval-Augmented Generation (RAG)** diseñado con estándares de producción y 100% local:

```
PDFs ─▶ Extracción por página (pypdf)
     ─▶ Chunking con solapamiento y metadatos
     ─▶ Embeddings locales (SentenceTransformers)
     ─▶ Almacén Híbrido: pgvector (HNSW coseno) + FTS/BM25 (GIN) fusionados con RRF
     ─▶ Reranking local (Cross-Encoder)
     ─▶ Generación anclada con citas [doc_id p.X] (Ollama)
     ─▶ Evaluación automatizada: Recall@k, MRR y Faithfulness (AI-as-Judge)
```

---

## Requisitos

- **Python 3.11–3.13** y [`uv`](https://docs.astral.sh/uv/)
- **Docker Desktop** (para PostgreSQL 16 + `pgvector`)
- **Ollama** con un modelo local instalado (por defecto `qwen2:7b`)

---

## Inicio rápido

### 1. Instalar dependencias

```powershell
uv sync --extra dev --python 3.12
Copy-Item .env.example .env
```

### 2. Generar PDFs de ejemplo y dataset de 10 preguntas

```powershell
uv run python scripts/generate_sample_pdfs.py
```

Esto crea 4 PDFs técnicos multipágina en `data/pdfs/` y el dataset dorado en `data/eval_questions.json`.

### 3. Levantar PostgreSQL + pgvector (Docker)

```powershell
docker compose up -d
```

> **Modo sin Docker (`--backend memory`):** si Docker no está encendido, todos los scripts soportan `--backend memory` (usa `BM25Okapi` + similitud coseno en NumPy + RRF con la misma interfaz que `pgvector`).

### 4. Ingestar PDFs

```powershell
# Con PostgreSQL + pgvector
uv run python scripts/ingest.py --pdf-dir data/pdfs --reset

# O en modo local sin Docker
uv run python scripts/ingest.py --pdf-dir data/pdfs --backend memory --reset
```

### 5. Hacer una consulta con citas

```powershell
uv run python scripts/query.py "¿Cada cuántos días se rotan las claves CMK y los secretos de aplicación?"
```

### 6. Ejecutar evaluación (Recall@k, MRR y Faithfulness con AI-as-Judge)

```powershell
uv run python scripts/evaluate.py --dataset data/eval_questions.json --k 3
```

Genera una tabla comparativa (pre-rerank vs. post-rerank) y guarda el detalle completo en `eval_report.json`.

---

## Pruebas automatizadas

```powershell
uv run pytest -v
```

---

## Frases clave para diagnosticar los 3 fallos típicos en RAG

1. **Mal chunking:**
   > *"Si la respuesta correcta existe en el documento pero llega cortada a la mitad o mezclada con secciones irrelevantes, el cuello de botella es el chunking: ajusto el tamaño y el overlap respetando límites estructurales (títulos/párrafos) antes de tocar el LLM."*

2. **Retrieval irrelevante:**
   > *"Si el chunk correcto ni siquiera entra en el top-k (bajo Recall@k o MRR), es un problema de recuperación: combino búsqueda léxica (BM25/FTS) y vectorial con RRF para capturar tanto términos exactos como semántica, y añado un Cross-Encoder reranker para subir la evidencia útil a las primeras posiciones."*

3. **Alucinación:**
   > *"Si el chunk correcto sí está en el contexto pero el modelo inventa cifras o afirma cosas no soportadas (bajo Faithfulness con AI-as-Judge), es un fallo de generación: endurezco el prompt con abstención explícita, exijo citas verificables por afirmación (`[doc_id p.X]`), bajo la temperatura a 0 y valido la fidelidad automáticamente antes de desplegar."*

---

## Licencia

Distribuido bajo **Apache License 2.0**. Consulta el archivo [LICENSE](LICENSE).
