from io import BytesIO

from fastapi.testclient import TestClient
from pypdf import PdfWriter

from app.main import app


def test_health() -> None:
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_rejects_non_pdf() -> None:
    response = TestClient(app).post(
        "/documents", files={"file": ("notes.txt", b"text", "text/plain")}
    )
    assert response.status_code == 400


def test_ask_without_documents() -> None:
    response = TestClient(app).post("/ask", json={"question": "O que há no documento?"})
    assert response.status_code == 200
    assert response.json()["sources"] == []


def test_uploads_pdf() -> None:
    pdf = BytesIO()
    writer = PdfWriter()
    writer.add_blank_page(width=72, height=72)
    writer.write(pdf)
    response = TestClient(app).post(
        "/documents", files={"file": ("empty.pdf", pdf.getvalue(), "application/pdf")}
    )
    assert response.status_code == 201
    assert response.json()["pages"] == 1
