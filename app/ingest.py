from __future__ import annotations

import hashlib
import re
from pathlib import Path

from pypdf import PdfReader

from app.retriever import Chunk, VectorStore


def extract_pages(path: Path) -> list[str]:
    reader = PdfReader(str(path))
    return [(page.extract_text() or "").strip() for page in reader.pages]


def chunk_text(text: str, size: int = 800, overlap: int = 120) -> list[str]:
    words = re.findall(r"\S+", text)
    if not words:
        return []
    step = max(1, size - overlap)
    return [" ".join(words[start : start + size]) for start in range(0, len(words), step)]


def ingest_pdf(path: Path, document_id: str, filename: str, store: VectorStore) -> tuple[int, int]:
    pages = extract_pages(path)
    chunks: list[Chunk] = []
    for page_number, page_text in enumerate(pages, start=1):
        for index, text in enumerate(chunk_text(page_text)):
            chunk_id = hashlib.sha1(f"{document_id}:{page_number}:{index}".encode()).hexdigest()[
                :12
            ]
            chunks.append(
                Chunk(
                    document_id=document_id,
                    filename=filename,
                    page=page_number,
                    chunk_id=chunk_id,
                    text=text,
                )
            )
    store.add(chunks)
    return len(pages), len(chunks)
