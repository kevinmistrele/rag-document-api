from __future__ import annotations

import os
from collections.abc import Iterable, Iterator

from app.retriever import Chunk


def _context(matches: list[tuple[Chunk, float]]) -> str:
    return "\n\n".join(
        f"[{chunk.filename}, page {chunk.page}] {chunk.text}" for chunk, _ in matches
    )


def _messages(question: str, matches: list[tuple[Chunk, float]]) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": "Answer only from the context. If unavailable, say you did not find it. Cite sources as [file, page N].",
        },
        {"role": "user", "content": f"Context:\n{_context(matches)}\n\nQuestion: {question}"},
    ]


def _openai_stream(question: str, matches: list[tuple[Chunk, float]]) -> Iterator[str]:
    from openai import OpenAI  # type: ignore[import-not-found]

    stream = OpenAI(api_key=os.environ["OPENAI_API_KEY"]).chat.completions.create(
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        temperature=0,
        messages=_messages(question, matches),
        stream=True,
    )
    for event in stream:
        content = event.choices[0].delta.content
        if content:
            yield content


def generate_answer(question: str, matches: list[tuple[Chunk, float]]) -> str:
    if not matches:
        return "I did not find enough information in the indexed documents to answer."
    if os.getenv("OPENAI_API_KEY"):
        try:
            return "".join(_openai_stream(question, matches))
        except Exception:
            pass
    excerpts = " ".join(chunk.text for chunk, _ in matches[:3])
    return f"Based on the documents, I found: {excerpts[:1200]}"


def stream_answer(question: str, matches: list[tuple[Chunk, float]]) -> Iterable[str]:
    if not matches:
        yield "I did not find enough information in the indexed documents to answer."
        return
    if os.getenv("OPENAI_API_KEY"):
        try:
            yield from _openai_stream(question, matches)
            return
        except Exception:
            pass
    yield from (f"{word} " for word in generate_answer(question, matches).split())
