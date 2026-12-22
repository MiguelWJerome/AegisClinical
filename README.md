# Aegis Clinical

Live demo: https://aegis-clinical.miguelwjerome.workers.dev — GitHub: https://github.com/MiguelWJerome/AegisClinical

## What it does
Aegis Clinical is a clinical document synthesis tool designed around HIPAA Safe Harbor redaction. It extracts text from uploaded PDFs, redacts Protected Health Information (names, dates, MRNs, phone numbers, emails, SSNs, locations, and organizations) with spaCy NER and regex before ingestion, stores embeddings in ChromaDB, and answers questions with a local LLM via Ollama over a FastAPI streaming backend.

## How it works
- **PHI Redaction:** Extracts PDF text with `pdfplumber`, masks structured IDs (MRN, SSN, email, phone) via regex first, then scrubs named entities (`PERSON`, `DATE`, `GPE`, `ORG`) with spaCy (`en_core_web_sm`).
- **Chunking & Indexing:** Splits scrubbed text on sentence boundaries (50-word soft limit, 1-sentence overlap), embeds with `BAAI/bge-small-en-v1.5`, and stores vectors in ChromaDB alongside a SQLite document registry.
- **Streaming Q&A:** Retrieves the top-k matching chunks and streams answers from `llama3.2:3b` (Ollama) via FastAPI Server-Sent Events (`/query-stream`).
- **Deployment:** Packaged with Docker (`Dockerfile.cloudflare` + Cloudflare Workers/Containers with a demo passcode gate, plus `docker-compose.yml` and `nginx.conf` for self-hosting).

## Tech stack
Python 3.11, FastAPI, Uvicorn, Pydantic, spaCy, pdfplumber, ChromaDB, Sentence Transformers, Ollama, SQLite, Docker, Nginx, Cloudflare Workers/Containers, pytest.

## Note
This is a portfolio project built for synthetic and demo data only—not a certified medical or HIPAA-compliant production system.
