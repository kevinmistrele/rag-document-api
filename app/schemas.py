from pydantic import BaseModel, Field


class Source(BaseModel):
    document_id: str
    filename: str
    page: int
    chunk_id: str
    score: float
    text: str


class DocumentResponse(BaseModel):
    document_id: str
    filename: str
    pages: int
    chunks: int


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    top_k: int = Field(default=5, ge=1, le=20)


class AskResponse(BaseModel):
    answer: str
    sources: list[Source]
