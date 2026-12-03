from pathlib import Path
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from rag_pipeline import query_db, redact_and_embedd_pdf, redact_phi

class NotePayload(BaseModel):
    note: str

class RedactResponse(BaseModel):
    original: str
    redacted: str

app = FastAPI(title="AegisClinical PHI Redaction Service")

INDEX_FILE = Path(__file__).parent / "templates" / "index.html"

@app.get("/", response_class=HTMLResponse)
def index():
    if INDEX_FILE.exists():
        return INDEX_FILE.read_text(encoding="utf-8")
    return "<h1>Aegis Clinical</h1><p>Template loading...</p>"