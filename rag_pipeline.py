import re, chromadb, ollama, pdfplumber, spacy
from functools import lru_cache
from sentence_transformers import SentenceTransformer

nlp = spacy.load("en_core_web_sm")
PHI_LABELS = {"PERSON", "DATE", "GPE", "ORG"}
REGEX_MASKS = [
    (re.compile(r"\b(?:MRN|Medical Record(?:\s*(?:No|Number|#))?)[:#\s-]*[A-Z0-9-]{6,12}\b", re.I), "[REDACTED_MRN]"),
    (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[REDACTED_SSN]"),
    (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[REDACTED_EMAIL]"),
    (re.compile(r"(?<!\d)(?:\+?1[-.\s]?)?(?:\(\d{3}\)[-.\s]?|\d{3}[-.\s])\d{3}[-.\s]\d{4}\b"), "[REDACTED_PHONE]"),
]

@lru_cache(maxsize=2)
def get_embedder(model_name: str = "BAAI/bge-small-en-v1.5") -> SentenceTransformer:
    """Cache embedding model weights once per process to avoid per-request reloads."""
    return SentenceTransformer(model_name)

def redact_phi(text: str) -> str:
    """Redacts deterministic PHI regex patterns first, then spaCy NER entities."""
    redacted = text
    for pattern, token in REGEX_MASKS:
        redacted = pattern.sub(token, redacted)
    doc = nlp(redacted)
    for ent in reversed(doc.ents):
        if ent.label_ in PHI_LABELS and "REDACTED_" not in ent.text:
            redacted = redacted[:ent.start_char] + f"[REDACTED_{ent.label_}]" + redacted[ent.end_char:]
    return redacted

def chunk_text(text: str, soft_maximum_words_limit: int = 50) -> list[str]:
    """Splits text along sentence boundaries with 1-sentence sliding overlap."""
    sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', text) if s.strip()]
    chunks, current = [], []
    for s in sentences:
        if sum(len(x.split()) for x in current) + len(s.split()) > soft_maximum_words_limit and current:
            chunks.append(" ".join(current))
            current = [current[-1]]
        current.append(s)
    if current:
        chunks.append(" ".join(current))
    return chunks

def redact_and_embedd_pdf(file_path, chromadb_name, soft_maximum_words_limit=50, embedding_model="BAAI/bge-small-en-v1.5"):
    """Redacts and embeds a PDF file into a ChromaDB collection."""
    with pdfplumber.open(file_path) as pdf:
        raw_text = "\n".join(page.extract_text() or "" for page in pdf.pages)
    chunks = chunk_text(redact_phi(raw_text), soft_maximum_words_limit)
    if not chunks:
        return 0
    embedder = get_embedder(embedding_model)
    collection = chromadb.PersistentClient(path="./chroma_db").get_or_create_collection(chromadb_name)
    collection.upsert(ids=[f"chunk_{i}" for i in range(len(chunks))], documents=chunks, embeddings=embedder.encode(chunks).tolist())
    return len(chunks)
    

def retrieve_chunks(query: str, chroma_db_name: str, n_results: int = 5, embedding_model: str = "BAAI/bge-small-en-v1.5") -> list[str]:
    """Retrieves top-k matching chunks from an existing ChromaDB collection."""
    embedder = get_embedder(embedding_model)
    collection = chromadb.PersistentClient(path="./chroma_db").get_collection(chroma_db_name)
    count = collection.count()
    if count == 0:
        return []
    return collection.query(query_embeddings=embedder.encode([query]).tolist(), n_results=min(n_results, count))["documents"][0]

def build_rag_messages(query: str, hits: list[str]) -> list[dict]:
    return [
        {"role": "system", "content": "Answer ONLY using the provided Context. If missing, say 'Not in document.'"},
        {"role": "user", "content": f"Context:\n{chr(10).join(hits)}\n\nQuestion: {query}"},
    ]

def query_db(query, chroma_db_name, n_results=5, embedding_model="BAAI/bge-small-en-v1.5"):
    """Queries an existing ChromaDB collection and returns the full answer and citations."""
    hits = retrieve_chunks(query, chroma_db_name, n_results, embedding_model)
    response = ollama.chat(model="llama3.2:3b", messages=build_rag_messages(query, hits), options={"temperature": 0.0})["message"]["content"]
    return {"answer": response, "citations": hits}

def stream_rag_answer(query: str, hits: list[str]):
    """Yields token chunks from Ollama for SSE streaming."""
    stream = ollama.chat(model="llama3.2:3b", messages=build_rag_messages(query, hits), options={"temperature": 0.0}, stream=True)
    for chunk in stream:
        token = chunk.get("message", {}).get("content", "")
        if token:
            yield token
