"""Extracción de texto página por página desde archivos PDF."""

from __future__ import annotations

import re
from pathlib import Path

from pypdf import PdfReader

from rag_completo.models import PageDocument


def _clean_page_text(raw_text: str) -> str:
    """Normaliza espacios preservando saltos de párrafo."""
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_pdf(pdf_path: Path) -> list[PageDocument]:
    """Extrae páginas no vacías de un PDF conservando metadatos de página."""
    reader = PdfReader(str(pdf_path))
    doc_id = pdf_path.stem
    pages: list[PageDocument] = []

    for idx, page in enumerate(reader.pages, start=1):
        extracted = page.extract_text() or ""
        cleaned = _clean_page_text(extracted)
        if cleaned:
            pages.append(
                PageDocument(
                    doc_id=doc_id,
                    source_file=pdf_path.name,
                    page_number=idx,
                    text=cleaned,
                )
            )
    return pages


def load_pdfs_from_dir(pdf_dir: Path) -> list[PageDocument]:
    """Carga todos los PDFs de un directorio en orden determinista."""
    if not pdf_dir.exists():
        raise FileNotFoundError(f"No existe el directorio de PDFs: {pdf_dir}")

    pdf_files = sorted(pdf_dir.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No se encontraron archivos .pdf en {pdf_dir}")

    all_pages: list[PageDocument] = []
    for pdf_file in pdf_files:
        all_pages.extend(load_pdf(pdf_file))
    return all_pages
