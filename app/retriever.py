from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import cast


@dataclass
class Chunk:
    document_id: str
    filename: str
    page: int
    chunk_id: str
    text: str


def embed(text: str, dimensions: int = 256) -> list[float]:
    vector = [0.0] * dimensions
    for token in re.findall(r"\w+", text.lower()):
        digest = int.from_bytes(token.encode()[:8].ljust(8, b"\0"), "little")
        vector[digest % dimensions] += 1.0
    norm = math.sqrt(sum(value * value for value in vector)) or 1.0
    return [value / norm for value in vector]


class VectorStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.records: list[dict[str, object]] = []
        if path.exists():
            self.records = json.loads(path.read_text(encoding="utf-8"))

    def add(self, chunks: list[Chunk]) -> None:
        self.records.extend({**asdict(chunk), "embedding": embed(chunk.text)} for chunk in chunks)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.records, ensure_ascii=False), encoding="utf-8")

    def search(self, question: str, top_k: int) -> list[tuple[Chunk, float]]:
        query = embed(question)
        ranked: list[tuple[Chunk, float]] = []
        for record in self.records:
            vector = cast(list[float], record["embedding"])
            score = sum(a * b for a, b in zip(query, vector))
            chunk = Chunk(
                document_id=cast(str, record["document_id"]),
                filename=cast(str, record["filename"]),
                page=cast(int, record["page"]),
                chunk_id=cast(str, record["chunk_id"]),
                text=cast(str, record["text"]),
            )
            ranked.append(
                (
                    chunk,
                    score,
                )
            )
        return sorted(ranked, key=lambda item: item[1], reverse=True)[:top_k]

    @property
    def count(self) -> int:
        return len(self.records)
