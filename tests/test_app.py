from io import BytesIO
from unittest.mock import patch
from fastapi.testclient import TestClient
import rag_pipeline
import server

def test_redact_phi_masks_all_categories():
    sample = (
        "Patient Marcus Vance (MRN: A123456, SSN: 123-45-6789) "
        "called 513-555-0199 from Cincinnati or emailed mvance@hospital.org on 11/27/2026."
    )
    out = rag_pipeline.redact_phi(sample)
    for token in ["[REDACTED_PERSON]", "[REDACTED_MRN]", "[REDACTED_SSN]", "[REDACTED_PHONE]", "[REDACTED_EMAIL]", "[REDACTED_DATE]"]:
        assert token in out
    assert "123-45-6789" not in out and "mvance@hospital.org" not in out

def test_chunk_text_respects_soft_limit_and_overlap():
    text = "First sentence has five words. Second sentence has five words. Third sentence has five words."
    chunks = rag_pipeline.chunk_text(text, soft_maximum_words_limit=10)
    assert len(chunks) == 2
    assert "Second sentence has five words." in chunks[0]
    assert "Second sentence has five words." in chunks[1]

def test_upload_and_query_endpoints(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "UPLOAD_DIR", tmp_path)
    monkeypatch.setattr(server, "DB_PATH", tmp_path / "test.db")
    server.init_db()
    client = TestClient(server.app)
    assert client.get("/").status_code == 200
    assert client.get("/health").json() == {"status": "ok"}
    assert client.post("/upload", files={"file": ("note.txt", b"hi", "text/plain")}).status_code == 400
    with patch("server.redact_and_embedd_pdf", return_value=3) as mock_embed:
        up = client.post("/upload", files={"file": ("chart.pdf", BytesIO(b"%PDF-1.4"), "application/pdf")})
    assert up.status_code == 200 and up.json()["chunks"] == 3 and mock_embed.called
    docs = client.get("/documents").json()
    assert len(docs) == 1 and docs[0]["filename"] == "chart.pdf"
    with patch("rag_pipeline.retrieve_chunks", return_value=["Patient vitals stable."]), \
         patch("rag_pipeline.ollama.chat", return_value={"message": {"content": "Vitals are stable."}}):
        q = client.post("/query", json={"embedding_id": docs[0]["embedding_id"], "question": "How are vitals?"})
    assert q.status_code == 200 and q.json()["answer"] == "Vitals are stable."
    with patch("server.retrieve_chunks", return_value=["Chunk A"]), \
         patch("server.stream_rag_answer", return_value=iter(["Hello", " world"])):
        s = client.post("/query-stream", json={"embedding_id": docs[0]["embedding_id"], "question": "Status?"})
    assert s.status_code == 200 and '"citations"' in s.text and '"Hello"' in s.text

def test_sample_documents_endpoints(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "UPLOAD_DIR", tmp_path)
    monkeypatch.setattr(server, "DB_PATH", tmp_path / "test.db")
    server.init_db()
    client = TestClient(server.app)
    samples = client.get("/samples").json()
    assert len(samples) >= 2 and samples[0]["filename"].endswith(".pdf")
    assert client.post("/load-sample", json={"filename": "../secret.pdf"}).status_code == 404
    with patch("server.redact_and_embedd_pdf", return_value=6) as mock_embed:
        res = client.post("/load-sample", json={"filename": samples[0]["filename"]})
    assert res.status_code == 200 and res.json()["chunks"] == 6 and mock_embed.called
