"""
Central configuration for the Domain-Specific RAG Chatbot backend.

Uses relative paths from the project root and allows overrides via environment
variables (or an optional .env file in the project root).
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Resolve project root dynamically (one level up from backend/config.py)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Load environment variables from .env if present
load_dotenv(PROJECT_ROOT / ".env")


def _resolve_path(env_var: str, default_relative: str) -> Path:
    """Resolve a path from an environment variable relative to PROJECT_ROOT."""
    raw = os.getenv(env_var, default_relative)
    path = Path(raw)
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


# Domain configuration
RAG_DOMAIN: str = os.getenv("RAG_DOMAIN", "AI & Machine Learning")

# Supported document file extensions
SUPPORTED_EXTENSIONS: tuple[str, ...] = tuple(
    ext.strip().lower()
    for ext in os.getenv("SUPPORTED_EXTENSIONS", ".pdf,.txt").split(",")
    if ext.strip()
)

# Data directories
DOCUMENTS_DIR: Path = _resolve_path("DOCUMENTS_DIR", "data/documents")
CHROMA_DB_DIR: Path = _resolve_path("CHROMA_DB_DIR", "data/chroma_db")

# Chunking parameters (Phase 2)
CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "500"))
CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "100"))

# Retrieval parameters (Phase 5)
TOP_K: int = int(os.getenv("TOP_K", "4"))
SIMILARITY_THRESHOLD: float = float(os.getenv("SIMILARITY_THRESHOLD", "0.30"))

# Model settings (Phase 3 & Phase 6)
EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
OLLAMA_HOST: str = os.getenv("OLLAMA_HOST", "http://localhost:11434")
CHROMA_COLLECTION_NAME: str = os.getenv("CHROMA_COLLECTION_NAME", "domain_rag_kb")

# Backend API / Frontend connection settings (Phase 8)
BACKEND_HOST: str = os.getenv("BACKEND_HOST", "127.0.0.1")
BACKEND_PORT: int = int(os.getenv("BACKEND_PORT", "8000"))
FRONTEND_PORT: int = int(os.getenv("FRONTEND_PORT", "7860"))
