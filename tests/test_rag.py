import os
import tempfile
from unittest.mock import patch, MagicMock
from fastapi.testclient import TestClient

from app.config import get_settings
from app.ingest import _make_doc_id, _load_html
from app.main import app


def test_config_settings():
    """Verify that settings are loaded correctly with reasonable defaults."""
    settings = get_settings()
    assert settings.CHUNK_SIZE > 0
    assert settings.CHUNK_OVERLAP >= 0
    assert settings.TOP_K > 0
    assert settings.EMBED_MODEL is not None


def test_doc_id_portability():
    """Verify that doc_id uses relative path hashing and is cross-platform portable."""
    cwd = os.getcwd()
    path_abs = os.path.join(cwd, "docs", "test.pdf")
    path_rel = os.path.join(".", "docs", "test.pdf")

    id1 = _make_doc_id(path_abs, 0)
    id2 = _make_doc_id(path_rel, 0)

    # Absolute path should match its relative counterpart (normalized relative to CWD)
    assert id1 == id2

    # Separators should be normalized (Windows \\ vs Unix /)
    id_win = _make_doc_id("docs\\test.pdf", 0)
    id_unix = _make_doc_id("docs/test.pdf", 0)
    assert id_win == id_unix


def test_html_loader():
    """Verify HTML text extractor strips HTML tags correctly."""
    html_content = """
    <html>
        <head><title>Test Doc</title></head>
        <body>
            <h1>Heading</h1>
            <p>This is a test paragraph.</p>
        </body>
    </html>
    """
    with tempfile.NamedTemporaryFile(suffix=".html", mode="w+", delete=False, encoding="utf-8") as f:
        f.write(html_content)
        temp_path = f.name

    try:
        text = _load_html(temp_path)
        assert "Heading" in text
        assert "This is a test paragraph." in text
        assert "<html>" not in text
    finally:
        os.remove(temp_path)


@patch("app.main.get_collection_count")
def test_fastapi_health(mock_count):
    """Verify that the health check endpoint returns 200 OK and valid schemas."""
    mock_count.return_value = 42
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["vector_count"] == 42
    assert "embed_model" in data
    assert "llm_model" in data


@patch("app.main.rag_query")
def test_fastapi_query_error_propagation(mock_query):
    """Verify that a query execution error propagates a 502 Bad Gateway response."""
    mock_query.return_value = {
        "question": "What is RAG?",
        "answer": "",
        "error": "Groq API Key Invalid",
        "latency_ms": 100.0,
        "chunk_count": 0,
        "total_tokens": 0
    }
    client = TestClient(app)
    response = client.post("/query", json={"question": "What is RAG?"})
    assert response.status_code == 502
    assert "LLM generation failed" in response.json()["detail"]
