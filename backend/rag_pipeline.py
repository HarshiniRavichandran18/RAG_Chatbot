"""
End-to-End RAG Pipeline (Phase 7 — Backend).

Connects Document Processing -> Embeddings -> ChromaDB -> Retrieval ->
Ollama LLM (plus optional Phase 9 Advanced RAG features) into clean functions.
"""

import shutil
import time
from pathlib import Path
from typing import Any

from backend.advanced_rag import (
    check_duplicate_document,
    evaluate_answer,
    evaluate_retrieval,
    hybrid_search,
    rerank_chunks,
    rewrite_with_history,
    transform_query,
)
from backend.config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    DOCUMENTS_DIR,
    SIMILARITY_THRESHOLD,
    TOP_K,
)
from backend.document_processor import process_document
from backend.embeddings import embed_texts
from backend.knowledge_base import ensure_directories, get_kb_summary, validate_document
from backend.llm_client import generate_answer
from backend.retriever import retrieve_context
from backend.vector_store import add_chunks, delete_document_chunks, list_indexed_documents


def ingest_file(
    file_path: Path,
    skip_duplicates: bool = True,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
    copy_to_kb: bool = False,
) -> dict[str, Any]:
    """
    Process, embed, and store a single document in ChromaDB.
    """
    ensure_directories()
    is_valid, reason = validate_document(file_path)
    if not is_valid:
        return {
            "status": "error",
            "document_name": file_path.name,
            "chunks_added": 0,
            "message": reason,
        }

    if skip_duplicates:
        is_dup, existing_name = check_duplicate_document(file_path)
        if is_dup:
            return {
                "status": "duplicate",
                "document_name": file_path.name,
                "chunks_added": 0,
                "message": f"Duplicate content already indexed as '{existing_name}'.",
            }

    target_path = file_path
    if copy_to_kb and file_path.resolve().parent != DOCUMENTS_DIR.resolve():
        target_path = DOCUMENTS_DIR / file_path.name
        shutil.copy2(file_path, target_path)

    chunks = process_document(
        target_path, chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    texts = [chunk["text"] for chunk in chunks]
    vectors = embed_texts(texts)

    # Replace stale chunks if re-indexing a file with the same filename
    delete_document_chunks(target_path.name)
    stored = add_chunks(chunks, vectors)

    return {
        "status": "success",
        "document_name": target_path.name,
        "chunks_added": stored,
        "message": f"Indexed {stored} chunk(s) from '{target_path.name}'.",
    }


def ingest_all_documents(
    docs_dir: Path | None = None,
    skip_duplicates: bool = True,
) -> dict[str, Any]:
    """Ingest all valid documents found in data/documents/."""
    summary = get_kb_summary(docs_dir)
    results = []
    total_chunks = 0

    for doc in summary["documents"]:
        if not doc["is_valid"]:
            results.append(
                {
                    "status": "skipped",
                    "document_name": doc["name"],
                    "chunks_added": 0,
                    "message": doc["status"],
                }
            )
            continue

        res = ingest_file(doc["path"], skip_duplicates=skip_duplicates)
        results.append(res)
        total_chunks += res.get("chunks_added", 0)

    return {
        "processed_files": len(results),
        "total_chunks_added": total_chunks,
        "details": results,
    }


def _format_sources(contexts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deduplicate and format source citations for the UI/API response."""
    sources: list[dict[str, Any]] = []
    seen: set[tuple[str, int]] = set()
    for chunk in contexts:
        meta = chunk.get("metadata", {})
        doc_name = str(meta.get("document_name", "Unknown"))
        page = int(meta.get("page_number", 1))
        key = (doc_name, page)
        if key not in seen:
            seen.add(key)
            sources.append(
                {
                    "document_name": doc_name,
                    "page_number": page,
                    "similarity": chunk.get("similarity", 0.0),
                    "snippet": chunk["text"][:220].replace("\n", " "),
                }
            )
    return sources


def ask_question(
    question: str,
    top_k: int = TOP_K,
    similarity_threshold: float = SIMILARITY_THRESHOLD,
    chat_history: list[dict[str, str]] | None = None,
    document_filter: str | None = None,
    use_hybrid: bool = False,
    use_rerank: bool = False,
    use_query_rewrite: bool = False,
    use_conversation_context: bool = False,
    run_eval: bool = False,
) -> dict[str, Any]:
    """
    Execute the complete RAG workflow for a user question.
    """
    start_time = time.perf_counter()
    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    effective_query = question.strip()

    # Optional conversation-aware query rewriting
    if use_conversation_context and chat_history:
        effective_query = rewrite_with_history(effective_query, chat_history)

    # Optional query transformation
    if use_query_rewrite:
        effective_query = transform_query(effective_query)

    # Fetch extra candidates if reranking is enabled
    fetch_k = top_k * 2 if use_rerank else top_k

    if use_hybrid:
        chunks = hybrid_search(
            query=effective_query,
            top_k=fetch_k,
            similarity_threshold=similarity_threshold,
            document_filter=document_filter,
        )
    else:
        retrieval = retrieve_context(
            query=effective_query,
            top_k=fetch_k,
            similarity_threshold=similarity_threshold,
            document_filter=document_filter,
        )
        chunks = retrieval["results"]

    if use_rerank and chunks:
        chunks = rerank_chunks(effective_query, chunks, top_k=top_k)
    else:
        chunks = chunks[:top_k]

    answer = generate_answer(
        query=question.strip(),
        contexts=chunks,
        chat_history=chat_history if use_conversation_context else None,
    )

    elapsed = round(time.perf_counter() - start_time, 2)
    sources = _format_sources(chunks)

    evaluation: dict[str, Any] | None = None
    if run_eval:
        evaluation = {
            "retrieval": evaluate_retrieval(effective_query, chunks),
            "answer": evaluate_answer(effective_query, answer, chunks),
        }

    return {
        "question": question.strip(),
        "effective_query": effective_query,
        "answer": answer,
        "sources": sources,
        "retrieved_chunks": chunks,
        "response_time_sec": elapsed,
        "evaluation": evaluation,
    }


if __name__ == "__main__":
    print("Ingesting sample documents...")
    ingest_res = ingest_all_documents()
    print(ingest_res)
    print("\nIndexed documents:", list_indexed_documents())
