"""Local Ollama HTTP client for grounded citation generation and AI-as-Judge evaluation."""

from __future__ import annotations

import json
import re
from typing import Any

import httpx

from rag_completo.models import JudgeResult, RetrievedChunk

_CITATION_RE = re.compile(r"\[([a-zA-Z0-9_\-]+)\s+p\.(\d+)\]")


def extract_citations(answer: str) -> list[str]:
    """Extract [doc_id p.X] citation labels while preserving order and deduplicating."""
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
            f"Passage {idx} — Source: {chunk.citation_label}\n"
            f"{chunk.content}"
        )
    return "\n\n---\n\n".join(blocks)


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    """Extract the first valid JSON object from an LLM response."""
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
    """Lightweight HTTP client for a local Ollama server."""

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
            return "I could not find enough information in the retrieved documents to answer this question."

        system_prompt = (
            "You are a technical assistant for AndesCloud Engineering. "
            "Answer ONLY using facts explicitly stated in the provided context passages. "
            "Strict rules:\n"
            "1. Every factual claim must end with its exact inline citation in the format [doc_id p.X], "
            "for example: [data_security_policy p.1].\n"
            "2. Never invent numbers, SLAs, policies, or details that are not present in the context.\n"
            "3. If the context does not contain the answer, explicitly state that there is not enough "
            "information in the provided documents.\n"
            "4. Respond in English, clearly, accurately, and concisely."
        )
        user_prompt = (
            f"Retrieved context:\n\n{_format_context(chunks)}\n\n"
            f"User question: {question}\n\n"
            "Grounded answer with exact citations:"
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
        """Evaluate faithfulness to retrieved context using AI-as-Judge."""
        system_prompt = (
            "You are a strict faithfulness evaluator for RAG systems. "
            "Verify whether EVERY factual claim in the ANSWER is directly supported by the retrieved CONTEXT.\n"
            "Do not rely on outside knowledge: if a claim is not present in the context, mark it as unsupported.\n"
            "Return EXCLUSIVELY a valid JSON object matching this schema:\n"
            "{\n"
            '  "supported_claims": ["supported claim 1", ...],\n'
            '  "unsupported_claims": ["unsupported or fabricated claim 1", ...],\n'
            '  "faithfulness_score": 0.0 to 1.0,\n'
            '  "reasoning": "brief explanation in English"\n'
            "}\n"
            "Where faithfulness_score = len(supported_claims) / max(1, len(supported_claims) + len(unsupported_claims))."
        )
        user_prompt = (
            f"QUESTION:\n{question}\n\n"
            f"RETRIEVED CONTEXT:\n{_format_context(chunks)}\n\n"
            f"RAG SYSTEM ANSWER:\n{answer}\n\n"
            "Evaluate faithfulness and respond with JSON only:"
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
                unsupported_claims=[f"Failed to parse judge output: {exc}"],
                reasoning="Could not parse the JSON returned by the judge model.",
                raw_response=raw,
            )
