"""Cliente local de Ollama para generación con citas y evaluación AI-as-Judge."""

from __future__ import annotations

import json
import re
from typing import Any

import httpx

from rag_completo.models import JudgeResult, RetrievedChunk

_CITATION_RE = re.compile(r"\[([a-zA-Z0-9_\-]+)\s+p\.(\d+)\]")


def extract_citations(answer: str) -> list[str]:
    """Extrae etiquetas de citas con formato [doc_id p.X] manteniendo orden sin duplicados."""
    seen: set[str] = set()
    citations: list[str] = []
    for doc_id, page in _CITATION_RE.findall(answer):
        label = f"[{doc_id} p.{page}]"
        if label not in seen:
            seen.add(label)
            citations.append(label)
    return citations


def _format_context(chunks: list[RetrievedChunk]) -> str:
    blocks = []
    for idx, chunk in enumerate(chunks, start=1):
        blocks.append(
            f"Fragmento {idx} — Fuente: {chunk.citation_label}\n"
            f"{chunk.content}"
        )
    return "\n\n---\n\n".join(blocks)


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    """Extrae el primer objeto JSON válido de una respuesta LLM."""
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            raise
        return json.loads(match.group(0))


class OllamaClient:
    """Cliente HTTP ligero para el servidor local de Ollama."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "qwen2:7b",
        judge_model: str | None = None,
        timeout_seconds: float = 300.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.judge_model = judge_model or model
        self.timeout_seconds = timeout_seconds

    def _chat(
        self,
        messages: list[dict[str, str]],
        model: str,
        temperature: float = 0.0,
        json_mode: bool = False,
    ) -> str:
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": temperature, "num_predict": 384},
        }
        if json_mode:
            payload["format"] = "json"

        with httpx.Client(timeout=self.timeout_seconds) as client:
            resp = client.post(f"{self.base_url}/api/chat", json=payload)
            resp.raise_for_status()
            data = resp.json()
        return str(data["message"]["content"]).strip()

    def generate_grounded_answer(
        self,
        question: str,
        chunks: list[RetrievedChunk],
    ) -> str:
        if not chunks:
            return "No encuentro suficiente información en los documentos recuperados para responder esta pregunta."

        system_prompt = (
            "Eres un asistente técnico de AndesCloud Ingeniería. "
            "Responde ÚNICAMENTE utilizando la información explícita en los fragmentos de contexto proporcionados. "
            "Reglas estrictas:\n"
            "1. Cada afirmación factual debe incluir su cita exacta al final usando el formato [doc_id p.X], "
            "por ejemplo: [politica_seguridad_datos p.1].\n"
            "2. No inventes cifras, plazos, políticas ni detalles que no aparezcan en el contexto.\n"
            "3. Si el contexto no contiene la respuesta, indica explícitamente que no hay suficiente información "
            "en los documentos proporcionados.\n"
            "4. Responde en español, de forma clara, precisa y concisa."
        )
        user_prompt = (
            f"Contexto recuperado:\n\n{_format_context(chunks)}\n\n"
            f"Pregunta del usuario: {question}\n\n"
            "Respuesta con citas exactas:"
        )
        return self._chat(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            model=self.model,
            temperature=0.0,
        )

    def judge_faithfulness(
        self,
        question: str,
        answer: str,
        chunks: list[RetrievedChunk],
    ) -> JudgeResult:
        """Evalúa faithfulness (fidelidad al contexto) mediante AI-as-Judge."""
        system_prompt = (
            "Eres un evaluador estricto de fidelidad (faithfulness) para sistemas RAG. "
            "Tu tarea es verificar si TODAS las afirmaciones factuales de la RESPUESTA están "
            "respaldadas directamente por el CONTEXTO recuperado.\n"
            "No evalúes con conocimiento externo: si una afirmación no aparece en el contexto, "
            "márcala como no respaldada (unsupported).\n"
            "Devuelve EXCLUSIVAMENTE un objeto JSON válido con esta estructura:\n"
            "{\n"
            '  "supported_claims": ["afirmación respaldada 1", ...],\n'
            '  "unsupported_claims": ["afirmación no respaldada o inventada 1", ...],\n'
            '  "faithfulness_score": 0.0 a 1.0,\n'
            '  "reasoning": "explicación breve en español"\n'
            "}\n"
            "Donde faithfulness_score = len(supported_claims) / max(1, len(supported_claims) + len(unsupported_claims))."
        )
        user_prompt = (
            f"PREGUNTA:\n{question}\n\n"
            f"CONTEXTO RECUPERADO:\n{_format_context(chunks)}\n\n"
            f"RESPUESTA DEL SISTEMA RAG:\n{answer}\n\n"
            "Evalúa la fidelidad y responde solo en JSON:"
        )
        raw = self._chat(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            model=self.judge_model,
            temperature=0.0,
            json_mode=True,
        )
        try:
            parsed = _extract_json_object(raw)
            supported = [str(c) for c in parsed.get("supported_claims", [])]
            unsupported = [str(c) for c in parsed.get("unsupported_claims", [])]
            total = len(supported) + len(unsupported)
            if total > 0:
                computed_score = len(supported) / total
            else:
                computed_score = float(parsed.get("faithfulness_score", 0.0))
            score = max(0.0, min(1.0, float(parsed.get("faithfulness_score", computed_score))))
            # Si el modelo entregó claims pero puso score incoherente, preferimos la razón exacta
            if total > 0:
                score = round(computed_score, 4)
            return JudgeResult(
                faithfulness_score=score,
                supported_claims=supported,
                unsupported_claims=unsupported,
                reasoning=str(parsed.get("reasoning", "")),
                raw_response=raw,
            )
        except Exception as exc:  # noqa: BLE001
            return JudgeResult(
                faithfulness_score=0.0,
                supported_claims=[],
                unsupported_claims=[f"Error parseando salida del juez: {exc}"],
                reasoning="No se pudo parsear el JSON devuelto por el modelo juez.",
                raw_response=raw,
            )
