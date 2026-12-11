from io import BytesIO

import pymupdf
import pytest

pytestmark = pytest.mark.db


def post(api, collection_id: str, name: str, data: bytes):
    return api.post(f"/collections/{collection_id}/documents", files={"file": (name, BytesIO(data))})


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
def test_upload_indexes_each_text_type(api, collection_id, tmp_path, name, data, kind):
    response = post(api, collection_id, name, data)

    assert response.status_code == 202
    body = response.json()
    assert body["kind"] == kind
    assert body["status"] == "indexed"
    assert body["chunk_count"] >= 1
    assert len(list(tmp_path.iterdir())) == 1

    document = api.get(f"/documents/{body['document_id']}").json()
    assert document["status"] == "indexed"
    assert document["chunk_count"] == body["chunk_count"]


def test_upload_pdf(api, collection_id):
    response = post(api, collection_id, "a.pdf", pdf_bytes("Page one text.", "Page two text."))

    assert response.status_code == 202
    assert response.json()["kind"] == "pdf"
    assert response.json()["chunk_count"] == 2


def test_document_without_text_returns_422_and_leaves_nothing_behind(api, collection_id, tmp_path):
    response = post(api, collection_id, "scan.pdf", pdf_bytes(""))

    assert response.status_code == 422
    assert list(tmp_path.iterdir()) == []


def test_invalid_utf8_after_the_first_4kb_returns_422(api, collection_id, tmp_path):
    response = post(api, collection_id, "late.txt", b"a" * 5000 + b"\xff\xfe")

    assert response.status_code == 422
    assert list(tmp_path.iterdir()) == []


def test_unsupported_type_returns_415(api, collection_id):
    assert post(api, collection_id, "a.docx", b"PK..").status_code == 415


def test_unknown_collection_returns_404(api):
    response = post(api, "11111111-1111-1111-1111-111111111111", "a.txt", b"hello")
    assert response.status_code == 404


def test_delete_removes_document_and_file(api, collection_id, tmp_path):
    document_id = post(api, collection_id, "a.txt", b"Some text.").json()["document_id"]

    assert api.delete(f"/documents/{document_id}").status_code == 204
    assert api.get(f"/documents/{document_id}").status_code == 404
    assert list(tmp_path.iterdir()) == []
