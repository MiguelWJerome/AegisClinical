import json, shutil, sqlite3, uuid
from pathlib import Path
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel
from rag_pipeline import query_db, redact_and_embedd_pdf, redact_phi, retrieve_chunks, stream_rag_answer

BASE_DIR = Path(__file__).parent
UPLOAD_DIR = BASE_DIR / "uploaded_documents"
UPLOAD_DIR.mkdir(exist_ok=True)
DB_PATH = BASE_DIR / "documents.db"

def init_db():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT, embedding_id TEXT UNIQUE NOT NULL,
                filename TEXT NOT NULL, file_path TEXT NOT NULL, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )"""
        )

init_db()

class NotePayload(BaseModel):
    note: str

class RedactResponse(BaseModel):
    original: str
    redacted: str

class QueryPayload(BaseModel):
    embedding_id: str
    question: str
    n_results: int = 5

app = FastAPI(title="AegisClinical PHI Redaction & RAG Service")
INDEX_FILE = BASE_DIR / "templates" / "index.html"

@app.get("/", response_class=HTMLResponse)
def index():
    return INDEX_FILE.read_text(encoding="utf-8") if INDEX_FILE.exists() else "<h1>Aegis Clinical</h1>"

@app.get("/documents")
def list_documents():
    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute("SELECT embedding_id, filename, created_at FROM documents ORDER BY id DESC").fetchall()
    return [{"embedding_id": r[0], "filename": r[1], "created_at": r[2]} for r in rows]

@app.post("/redact", response_model=RedactResponse)
def redact_endpoint(payload: NotePayload):
    return RedactResponse(original=payload.note, redacted=redact_phi(payload.note))

@app.post("/upload")
def upload_pdf(file: UploadFile = File(...)):
    safe_name = Path(file.filename or "").name
    if not safe_name.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")
    embedding_id = f"doc_{uuid.uuid4().hex[:16]}"
    dest = (UPLOAD_DIR / f"{embedding_id}_{safe_name}").resolve()
    with dest.open("wb") as buf:
        shutil.copyfileobj(file.file, buf)
    chunks = redact_and_embedd_pdf(str(dest), embedding_id)
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("INSERT INTO documents (embedding_id, filename, file_path) VALUES (?, ?, ?)", (embedding_id, safe_name, str(dest)))
    return {"embedding_id": embedding_id, "filename": safe_name, "file_path": str(dest), "chunks": chunks}

@app.post("/query")
def query_endpoint(payload: QueryPayload):
    try:
        return query_db(payload.question, payload.embedding_id, payload.n_results)
    except Exception as exc:
        raise HTTPException(status_code=404, detail=f"Collection query failed: {exc}")

@app.post("/query-stream")
def query_stream_endpoint(payload: QueryPayload):
    try:
        hits = retrieve_chunks(payload.question, payload.embedding_id, payload.n_results)
    except Exception as exc:
        raise HTTPException(status_code=404, detail=f"Collection not found: {exc}")

    def event_stream():
        yield f"data: {json.dumps({'type': 'citations', 'citations': hits})}\n\n"
        for token in stream_rag_answer(payload.question, hits):
            yield f"data: {json.dumps({'type': 'token', 'token': token})}\n\n"
        yield f"data: {json.dumps({'type': 'done'})}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")
