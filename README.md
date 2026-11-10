# AegisClinical 🛡️🩺

**Secure, Locally-Hosted Clinical Research & Medical Documentation Synthesis Engine**

AegisClinical is a privacy-first clinical document analysis platform. It enables healthcare researchers and clinicians to ingest unstructured clinical trials, medical literature, and patient records, automatically redact Protected Health Information (PHI) to maintain HIPAA-compliant standards, and query documents locally using an open-source clinical Large Language Model (LLM) powered by Retrieval-Augmented Generation (RAG).

---

## 🌟 Key Features

- **Automated PHI Sanitization Pipeline**: Pre-ingestion redaction of sensitive patient data (names, dates, MRNs, phone numbers, SSNs) using spaCy Named Entity Recognition (NER) and regex masks.
- **Privacy-First Local RAG Engine**: Embedding generation (e.g., `BAAI/bge-small-en-v1.5`) and vector storage via ChromaDB running 100% locally on-premises.
- **Clinical Model Inference**: Local LLM execution (e.g., BioMistral, Llama 3) via Ollama / vLLM. Zero patient data leaves your infrastructure.
- **High-Performance Async API**: Built with FastAPI, featuring streaming responses (Server-Sent Events) for low-latency interactive querying.
- **Enterprise DevOps Ready**: Fully containerized using Docker and Docker Compose, ready for AWS EC2 deployment behind an Nginx reverse proxy.

---

## 🏗️ Architecture

```
[ Frontend UI ] ---> [ FastAPI Backend ] ---> [ Security / Redaction Layer ]
                            |                             |
                            v                             v
                   [ Clinical LLM ] <----------> [ Vector Database (ChromaDB) ]
```

---

## 🛠️ Tech Stack

- **Backend & API**: Python 3.11+, FastAPI, Uvicorn, Pydantic
- **Security & NLP**: spaCy NER, Regex Sanitizer (HIPAA Safe Harbor standard)
- **AI & Retrieval**: LangChain, ChromaDB, Hugging Face Sentence Transformers, Ollama
- **DevOps & Cloud**: Docker, Docker Compose, Nginx, AWS EC2, Ubuntu Linux
