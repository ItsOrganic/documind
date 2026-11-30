from io import BytesIO

import pymupdf
import pytest
from fastapi.testclient import TestClient

from documind.api.routers import documents
from main import app

URL = "/collections/11111111-1111-1111-1111-111111111111/documents"


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(documents, "UPLOAD_DIR", tmp_path)
    return TestClient(app)


def post(client, name: str, data: bytes):
    return client.post(URL, files={"file": (name, BytesIO(data))})


def pdf_bytes(*pages: str) -> bytes:
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
    return doc.tobytes()


@pytest.mark.parametrize(
    ("name", "data", "kind"),
    [
        ("a.txt", b"One paragraph.\n\nAnother one.", "text"),
        ("a.md", b"# Title\n\nBody.\n\n## Sub\n\nMore.", "markdown"),
        ("a.html", b"<h1>Title</h1><p>Body.</p><h2>Sub</h2><p>More.</p>", "html"),
    ],
)
def test_upload_extracts_and_chunks_each_text_type(client, tmp_path, name, data, kind):
    response = post(client, name, data)

    assert response.status_code == 202
    assert response.json()["kind"] == kind
    assert response.json()["chunk_count"] >= 1
    assert len(list(tmp_path.iterdir())) == 1


def test_upload_pdf(client):
    response = post(client, "a.pdf", pdf_bytes("Page one text.", "Page two text."))

    assert response.status_code == 202
    assert response.json()["kind"] == "pdf"
    assert response.json()["chunk_count"] == 2


def test_document_without_text_returns_422_and_removes_the_file(client, tmp_path):
    response = post(client, "scan.pdf", pdf_bytes(""))

    assert response.status_code == 422
    assert list(tmp_path.iterdir()) == []


def test_invalid_utf8_after_the_first_4kb_returns_422(client, tmp_path):
    response = post(client, "late.txt", b"a" * 5000 + b"\xff\xfe")

    assert response.status_code == 422
    assert list(tmp_path.iterdir()) == []


def test_unsupported_type_returns_415(client):
    assert post(client, "a.docx", b"PK..").status_code == 415
