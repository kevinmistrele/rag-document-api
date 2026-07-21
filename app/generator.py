from __future__ import annotations

import os
from collections.abc import Iterable

from app.retriever import Chunk


def generate_answer(question: str, matches: list[tuple[Chunk, float]]) -> str:
    if not matches:
        return "Não encontrei informações suficientes nos documentos indexados para responder."
    api_key = os.getenv("OPENAI_API_KEY")
    if api_key:
        try:
            from openai import OpenAI  # type: ignore[import-not-found]

            context = "\n\n".join(
                f"[{chunk.filename}, página {chunk.page}] {chunk.text}" for chunk, _ in matches
            )
            response = OpenAI(api_key=api_key).chat.completions.create(
                model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
                temperature=0,
                messages=[
                    {
                        "role": "system",
                        "content": "Responda apenas com base no contexto. Se não houver resposta, diga que não encontrou. Cite fontes como [arquivo, página N].",
                    },
                    {"role": "user", "content": f"Contexto:\n{context}\n\nPergunta: {question}"},
                ],
            )
            return response.choices[0].message.content or "Não foi possível gerar uma resposta."
        except Exception:
            pass
    excerpts = " ".join(chunk.text for chunk, _ in matches[:3])
    return f"Com base nos documentos, encontrei: {excerpts[:1200]}"


def stream_text(text: str) -> Iterable[str]:
    for word in text.split():
        yield f"{word} "
