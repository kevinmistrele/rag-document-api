from __future__ import annotations

import os
import uuid
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse

from app.generator import generate_answer, stream_answer
from app.ingest import ingest_pdf
from app.retriever import VectorStore
from app.schemas import AskRequest, AskResponse, DocumentResponse, Source

DATA_DIR = Path(os.getenv("RAG_DATA_DIR", "data"))
STORE = VectorStore(DATA_DIR / "index.json")
app = FastAPI(title="RAG Document API", version="1.0.0")


@app.get("/health")
def health() -> dict[str, object]:
    return {"status": "ok", "chunks": STORE.count}


@app.post("/documents", response_model=DocumentResponse, status_code=201)
async def upload_document(file: UploadFile = File(...)) -> DocumentResponse:
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Apenas arquivos PDF são aceitos")
    document_id = str(uuid.uuid4())
    temporary = DATA_DIR / "uploads" / f"{document_id}.pdf"
    temporary.parent.mkdir(parents=True, exist_ok=True)
    temporary.write_bytes(await file.read())
    try:
        pages, chunks = ingest_pdf(temporary, document_id, file.filename, STORE)
    except Exception as exc:
        temporary.unlink(missing_ok=True)
        raise HTTPException(status_code=422, detail=f"Não foi possível ler o PDF: {exc}") from exc
    return DocumentResponse(
        document_id=document_id, filename=file.filename, pages=pages, chunks=chunks
    )


def answer(request: AskRequest) -> AskResponse:
    matches = STORE.search(request.question, request.top_k)
    sources = [
        Source(
            document_id=c.document_id,
            filename=c.filename,
            page=c.page,
            chunk_id=c.chunk_id,
            score=round(score, 4),
            text=c.text,
        )
        for c, score in matches
    ]
    return AskResponse(answer=generate_answer(request.question, matches), sources=sources)


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    return answer(request)


@app.get("/ask/stream")
def ask_stream(question: str, top_k: int = 5) -> StreamingResponse:
    request = AskRequest(question=question, top_k=top_k)
    matches = STORE.search(request.question, request.top_k)
    return StreamingResponse(
        stream_answer(request.question, matches), media_type="text/plain; charset=utf-8"
    )
