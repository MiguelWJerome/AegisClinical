import re, chromadb, ollama, pdfplumber, spacy
from sentence_transformers import SentenceTransformer

nlp = spacy.load("en_core_web_sm")
SSN_PATTERN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
PHI_LABELS = {"PERSON", "DATE", "GPE", "ORG"}

def redact_phi(text: str) -> str:
    """Redacts HIPAA-sensitive entities and SSNs from text before chunking."""
    doc = nlp(text)
    redacted = text
    # Traverse in reverse to preserve upstream character offsets
    for ent in reversed(doc.ents):
        if ent.label_ in PHI_LABELS:
            redacted = (
                redacted[:ent.start_char]
                + f"[REDACTED_{ent.label_}]"
                + redacted[ent.end_char:]
            )
    return SSN_PATTERN.sub("[REDACTED_SSN]", redacted)

def redact_and_embedd_pdf(file_path, chromadb_name, soft_maximum_words_limit=50, embedding_model="BAAI/bge-small-en-v1.5"):
    """Redacts and embeds a PDF file into a ChromaDB collection.

    Args:
        file_path (str): The path to the PDF file.
        chromadb_pathname (str): The name of the ChromaDB collection to create.
    """

    with pdfplumber.open(file_path) as pdf:
        raw_text = "\n".join(page.extract_text() or "" for page in pdf.pages)
    text = redact_phi(raw_text)
    sentences = re.split(r'(?<=[.!?])\s+', text)
    chunks, current = [], []

    for s in sentences:
        if sum(len(x.split()) for x in current) + len(s.split()) > soft_maximum_words_limit and current:
            chunks.append(" ".join(current))
            current = [current[-1]]
        current.append(s)
    if current:
        chunks.append(" ".join(current))

    embedder = SentenceTransformer(embedding_model)
    db = chromadb.PersistentClient(path="./chroma_db")
    collection = db.create_collection(chromadb_name)
    collection.upsert(
        ids=[f"chunk_{i}" for i in range(len(chunks))],
        documents=chunks,
        embeddings=embedder.encode(chunks).tolist(),
    )
    

def query_db(query, chroma_db_name, n_results = 5, embedding_model="BAAI/bge-small-en-v1.5"):
    """Queries a ChromaDB collection for relevant chunks and returns an answer.

    Args:
        query (str): The query to ask.
        chroma_db_name (str): The name of the ChromaDB collection to query.
    """
    embedder = SentenceTransformer(embedding_model)
    db = chromadb.PersistentClient(path="./chroma_db")
    collection = db.create_collection(chroma_db_name)
    hits = collection.query(query_embeddings=embedder.encode([query]).tolist(), n_results=n_results)["documents"][0]
    print("\n--- Retrieved Chunks ---\n", "\n---\n".join(hits))

    response = ollama.chat(
        model="llama3.2:3b",
        messages=[
            {"role": "system", "content": "Answer ONLY using the provided Context. If missing, say 'Not in document.'"},
            {"role": "user", "content": f"Context:\n{chr(10).join(hits)}\n\nQuestion: {query}"}
        ],
        options={"temperature": 0.0}
    )["message"]["content"]

    print(f"\n--- Answer ---\n{response}")
    return response
