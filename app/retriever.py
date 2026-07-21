from __future__ import annotations

import json
import math
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast


@dataclass
class Chunk:
    document_id: str
    filename: str
    page: int
    chunk_id: str
    text: str


class EmbeddingProvider:
    def __init__(self) -> None:
        self.model_name = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
        self._model: Any = None
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]

            self._model = SentenceTransformer(self.model_name)
        except Exception:
            self._model = None

    def encode(self, texts: list[str]) -> list[list[float]]:
        if self._model is not None:
            return cast(
                list[list[float]], self._model.encode(texts, normalize_embeddings=True).tolist()
            )
        return [self._hash_embed(text) for text in texts]

    @staticmethod
    def _hash_embed(text: str, dimensions: int = 256) -> list[float]:
        vector = [0.0] * dimensions
        for token in re.findall(r"\w+", text.lower()):
            digest = int.from_bytes(token.encode()[:8].ljust(8, b"\0"), "little")
            vector[digest % dimensions] += 1.0
        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        return [value / norm for value in vector]


class VectorStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.embedder = EmbeddingProvider()
        self._chroma: Any = None
        self.records: list[dict[str, object]] = []
        if os.getenv("VECTOR_BACKEND", "chroma").lower() == "chroma":
            try:
                import chromadb  # type: ignore[import-not-found]

                client = chromadb.PersistentClient(path=str(path.parent))
                self._chroma = client.get_or_create_collection("documents")
            except Exception:
                self._chroma = None
        if self._chroma is None and path.exists():
            self.records = cast(
                list[dict[str, object]], json.loads(path.read_text(encoding="utf-8"))
            )

    def add(self, chunks: list[Chunk]) -> None:
        if not chunks:
            return
        embeddings = self.embedder.encode([chunk.text for chunk in chunks])
        if self._chroma is not None:
            self._chroma.add(
                ids=[chunk.chunk_id for chunk in chunks],
                embeddings=embeddings,
                documents=[chunk.text for chunk in chunks],
                metadatas=[
                    {
                        "document_id": chunk.document_id,
                        "filename": chunk.filename,
                        "page": chunk.page,
                    }
                    for chunk in chunks
                ],
            )
            return
        self.records.extend(
            {**asdict(chunk), "embedding": embedding}
            for chunk, embedding in zip(chunks, embeddings)
        )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.records, ensure_ascii=False), encoding="utf-8")

    def search(self, question: str, top_k: int) -> list[tuple[Chunk, float]]:
        query = self.embedder.encode([question])[0]
        if self._chroma is not None:
            result = self._chroma.query(query_embeddings=[query], n_results=top_k)
            documents = result.get("documents", [[]])[0]
            metadatas = result.get("metadatas", [[]])[0]
            distances = result.get("distances", [[]])[0]
            return [
                (
                    Chunk(
                        document_id=str(metadata["document_id"]),
                        filename=str(metadata["filename"]),
                        page=int(metadata["page"]),
                        chunk_id=str(result["ids"][0][index]),
                        text=str(documents[index]),
                    ),
                    round(1.0 - float(distances[index]), 4),
                )
                for index, metadata in enumerate(metadatas)
            ]
        ranked: list[tuple[Chunk, float]] = []
        for record in self.records:
            vector = cast(list[float], record["embedding"])
            score = sum(a * b for a, b in zip(query, vector))
            ranked.append(
                (
                    Chunk(
                        document_id=cast(str, record["document_id"]),
                        filename=cast(str, record["filename"]),
                        page=cast(int, record["page"]),
                        chunk_id=cast(str, record["chunk_id"]),
                        text=cast(str, record["text"]),
                    ),
                    score,
                )
            )
        return sorted(ranked, key=lambda item: item[1], reverse=True)[:top_k]

    @property
    def count(self) -> int:
        if self._chroma is not None:
            return int(self._chroma.count())
        return len(self.records)
