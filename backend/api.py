"""
FastAPI Backend Server (Phase 8 — Backend).

Exposes REST endpoints so the Gradio frontend (or any other client) stays
cleanly decoupled from the RAG backend logic.
"""

import shutil
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from backend.advanced_rag import delete_document_everywhere, get_managed_documents
from backend.config import (
    EMBEDDING_MODEL,
    OLLAMA_MODEL,
    RAG_DOMAIN,
    SIMILARITY_THRESHOLD,
    TOP_K,
)
from backend.knowledge_base import ensure_directories, get_kb_summary
from backend.rag_pipeline import ask_question, ingest_all_documents, ingest_file


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Ensure directories exist and auto-index any pre-existing documents on boot."""
    ensure_directories()
    ingest_all_documents(skip_duplicates=True)
    yield


app = FastAPI(
    title="Domain-Specific RAG Chatbot API",
    version="1.0.0",
    lifespan=lifespan,
)


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1)
    chat_history: list[dict[str, str]] = Field(default_factory=list)
    top_k: int = Field(default=TOP_K, ge=1, le=10)
    similarity_threshold: float = Field(default=SIMILARITY_THRESHOLD, ge=0.0, le=1.0)
    document_filter: str | None = None
    use_hybrid: bool = False
    use_rerank: bool = False
    use_query_rewrite: bool = False
    use_conversation_context: bool = True
    run_eval: bool = False


@app.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok", "domain": RAG_DOMAIN}


@app.get("/kb/info")
def kb_info() -> dict[str, Any]:
    summary = get_kb_summary()
    indexed = get_managed_documents()
    return {
        "domain": summary["domain"],
        "embedding_model": EMBEDDING_MODEL,
        "llm_model": OLLAMA_MODEL,
        "supported_extensions": list(summary["supported_extensions"]),
        "disk_files": summary["valid_count"],
        "indexed_documents": indexed,
        "total_chunks": sum(doc["chunk_count"] for doc in indexed),
    }


@app.get("/documents")
def list_documents_endpoint() -> dict[str, Any]:
    return {"documents": get_managed_documents()}


@app.post("/documents/upload")
async def upload_documents(files: list[UploadFile] = File(...)) -> dict[str, Any]:
    if not files:
        raise HTTPException(status_code=400, detail="No files provided.")

    results: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_root = Path(tmp_dir)
        for upload in files:
            safe_name = Path(upload.filename or "uploaded_file").name
            temp_path = tmp_root / safe_name
            with temp_path.open("wb") as buffer:
                shutil.copyfileobj(upload.file, buffer)

            res = ingest_file(temp_path, skip_duplicates=True, copy_to_kb=True)
            results.append(res)

    return {"results": results, "indexed_documents": get_managed_documents()}


@app.delete("/documents/{document_name}")
def delete_document_endpoint(document_name: str) -> dict[str, Any]:
    # Prevent path traversal by forcing basename
    safe_name = Path(document_name).name
    result = delete_document_everywhere(safe_name)
    if result["chunks_removed"] == 0 and not result["file_deleted"]:
        raise HTTPException(status_code=404, detail=f"'{safe_name}' not found.")
    return result


@app.post("/chat")
def chat_endpoint(payload: ChatRequest) -> dict[str, Any]:
    try:
        return ask_question(
            question=payload.question,
            top_k=payload.top_k,
            similarity_threshold=payload.similarity_threshold,
            chat_history=payload.chat_history,
            document_filter=payload.document_filter or None,
            use_hybrid=payload.use_hybrid,
            use_rerank=payload.use_rerank,
            use_query_rewrite=payload.use_query_rewrite,
            use_conversation_context=payload.use_conversation_context,
            run_eval=payload.run_eval,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
