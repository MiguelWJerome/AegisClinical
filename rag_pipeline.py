import re, chromadb, ollama
from sentence_transformers import SentenceTransformer

"""
Chunk size: ~50 words
Overlap: 1 sentence
"""

BND_text = open("./BND.txt", "r", encoding="utf-8").read()
sentences = re.split(r'(?<=[.!?])\s+', BND_text)
chunks, current = [], []

for s in sentences:
    if sum(len(x.split()) for x in current) + len(s.split()) > 50 and current:
        chunks.append(" ".join(current))
        current = [current[-1]]
    current.append(s)
if current:
    chunks.append(" ".join(current))

embedder = SentenceTransformer("BAAI/bge-small-en-v1.5")
db = chromadb.PersistentClient(path="./chroma_db")
db.delete_collection("bnd_docs")
collection = db.create_collection("bnd_docs")
collection.upsert(
    ids=[f"chunk_{i}" for i in range(len(chunks))],
    documents=chunks,
    embeddings=embedder.encode(chunks).tolist(),
)

query = input("Query: ")
hits = collection.query(query_embeddings=embedder.encode([query]).tolist(), n_results=5)["documents"][0]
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
