import json
from io import BytesIO

import pytest
from redis import Redis

from documind.api.routers.ui import link_citations

pytestmark = pytest.mark.db

DOC = b"# Billing\n\nInvoices are sent on the first business day of every month.\n"


def test_link_citations_escapes_and_links_only_valid_labels():
    html = str(link_citations("<b>x</b> monthly [C1] [C7]", {"C1"}))
    assert "&lt;b&gt;x&lt;/b&gt;" in html
    assert '<a class="cite" href="#src-C1"' in html
    assert 'class="cite invalid"' in html and "[C7]" in html


def test_collection_flow(api, fake_llm):
    page = api.post("/ui/collections", data={"name": "Handbook"})
    assert page.status_code == 200 and "<h1>Handbook</h1>" in page.text
    collection_id = str(page.url).rsplit("/", 1)[-1]

    uploaded = api.post(
        f"/ui/collections/{collection_id}/documents", files={"file": ("guide.md", BytesIO(DOC), "text/markdown")}
    )
    assert "guide.md" in uploaded.text and 'class="status indexed"' in uploaded.text
    assert "every 2s" not in uploaded.text  # nothing pending: no polling

    bad = api.post(f"/ui/collections/{collection_id}/documents", files={"file": ("x.exe", BytesIO(b"MZ\x90"))})
    assert 'class="error"' in bad.text

    fake_llm.replies = [json.dumps({
        "answer": "On the first business day [C1].",
        "citations": [{"chunk_id": "C1", "quote": "first business day"}],
        "confidence": "high", "refused": False,
    })]
    answer = api.post(f"/ui/collections/{collection_id}/ask", data={"question": "When are invoices sent?", "mode": "hybrid"})
    assert '<a class="cite" href="#src-C1"' in answer.text
    assert 'id="src-C1"' in answer.text and "first business day of every month" in answer.text


def test_pending_documents_are_polled(api, collection_id, test_settings):
    from documind.api.deps import get_settings
    from main import app

    app.dependency_overrides[get_settings] = lambda: test_settings.model_copy(
        update={"ingest_mode": "queue", "ingest_stream": "test.ui.ingest"}
    )
    try:
        r = api.post(f"/ui/collections/{collection_id}/documents", files={"file": ("guide.md", BytesIO(DOC))})
    except Exception:  # noqa: BLE001
        pytest.skip("Redis not reachable")
    finally:
        Redis.from_url(test_settings.redis_url).delete("test.ui.ingest")
    assert 'hx-trigger="every 2s"' in r.text and "uploaded" in r.text


def test_evals_page_renders(api):
    r = api.get("/ui/evals")
    assert r.status_code == 200 and "Eval runs" in r.text


def test_root_redirects_to_ui(api):
    assert api.get("/", follow_redirects=False).headers["location"] == "/ui/collections"
