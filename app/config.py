"""
AegisClinical Configuration Module
Centralized settings for security, RAG, vector store, and LLM endpoints.
"""

from pathlib import Path
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
CHROMA_DIR = DATA_DIR / "chroma_db"

# Ensure runtime directories exist
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
CHROMA_DIR.mkdir(parents=True, exist_ok=True)


class Settings(BaseModel):
    # Application Info
    APP_NAME: str = "AegisClinical"
    APP_VERSION: str = "1.0.0"
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    DEBUG: bool = True

    # Storage Paths
    UPLOAD_PATH: Path = UPLOAD_DIR
    CHROMA_PATH: Path = CHROMA_DIR

    # Security & PHI Redaction
    SPACY_MODEL: str = "en_core_web_sm"
    ENABLE_NER: bool = True
    AUDIT_LOG_ENABLED: bool = True

    # RAG & Embeddings
    # Lightweight, fast, high-quality embedding model suitable for local CPU/GPU execution
    EMBEDDING_MODEL_NAME: str = "sentence-transformers/all-MiniLM-L6-v2"
    CHUNK_SIZE: int = 500
    CHUNK_OVERLAP: int = 60
    TOP_K_RESULTS: int = 4

    # LLM Settings
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    LLM_MODEL: str = "biomistral"
    FALLBACK_MODEL: str = "llama3"
    TEMPERATURE: float = 0.1
    MAX_TOKENS: int = 1024


settings = Settings()
