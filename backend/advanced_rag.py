"""
Advanced RAG Module (Phase 9 — Backend).

Provides modular, independent enhancements that plug cleanly into the core RAG
pipeline without rewriting the base architecture:
1. Metadata filtering
2. Hybrid search (semantic + TF-IDF keyword search)
3. Reranking retrieved chunks
4. Query transformation
5. Conversation-aware retrieval
6. Retrieval evaluation
7. Answer quality evaluation
8. Document management
9. Duplicate document detection
"""

import re
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity as sklearn_cosine

from backend.config import DOCUMENTS_DIR, SIMILARITY_THRESHOLD, TOP_K
from backend.document_processor import compute_file_hash
from backend.embeddings import embed_query
from backend.llm_client import call_ollama_text
from backend.vector_store import (
    delete_document_chunks,
    get_all_chunks,
    has_file_hash,
    list_indexed_documents,
    query_similar,
)


# ---------------------------------------------------------------------------
# 1. Metadata Filtering
# ---------------------------------------------------------------------------
def build_metadata_filter(
    document_name: str | None = None,
    page_number: int | None = None,
) -> dict[str, Any] | None:
    """Construct a ChromaDB metadata `where` filter."""
    clauses: list[dict[str, Any]] = []
    if document_name:
        clauses.append({"document_name": document_name})
    if page_number is not None:
        clauses.append({"page_number": int(page_number)})

    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


# ---------------------------------------------------------------------------
# 2. Hybrid Search (Semantic + TF-IDF Keyword Search)
# ---------------------------------------------------------------------------
def hybrid_search(
    query: str,
    top_k: int = TOP_K,
    alpha: float = 0.65,
    similarity_threshold: float = SIMILARITY_THRESHOLD,
    document_filter: str | None = None,
) -> list[dict[str, Any]]:
    """
    Combine dense vector similarity with TF-IDF keyword matching.

    final_score = alpha * semantic_similarity + (1 - alpha) * keyword_similarity
    """
    where = build_metadata_filter(document_name=document_filter)
    stored_chunks = get_all_chunks(where=where)
    if not stored_chunks:
        return []

    # Semantic scores across candidate pool
    query_vec = embed_query(query)
    semantic_hits = query_similar(
        query_embedding=query_vec,
        top_k=len(stored_chunks),
        where=where,
    )
    semantic_map = {item["chunk_id"]: item["similarity"] for item in semantic_hits}

    # Keyword scores using TF-IDF cosine similarity
    corpus = [chunk["text"] for chunk in stored_chunks]
    vectorizer = TfidfVectorizer(stop_words="english")
    try:
        tfidf_matrix = vectorizer.fit_transform(corpus)
        query_tfidf = vectorizer.transform([query])
        kw_scores = sklearn_cosine(query_tfidf, tfidf_matrix).flatten()
    except ValueError:
        kw_scores = np.zeros(len(stored_chunks))

    combined_results: list[dict[str, Any]] = []
    for chunk, kw_score in zip(stored_chunks, kw_scores):
        cid = chunk["chunk_id"]
        sem_score = semantic_map.get(cid, 0.0)
        hybrid_score = alpha * sem_score + (1.0 - alpha) * float(kw_score)

        # Keep chunks that pass either semantic threshold or strong hybrid/keyword match
        if sem_score >= similarity_threshold or hybrid_score >= similarity_threshold:
            combined_results.append(
                {
                    "chunk_id": cid,
                    "text": chunk["text"],
                    "metadata": chunk["metadata"],
                    "similarity": round(hybrid_score, 4),
                    "semantic_score": round(sem_score, 4),
                    "keyword_score": round(float(kw_score), 4),
                }
            )

    combined_results.sort(key=lambda x: x["similarity"], reverse=True)
    return combined_results[:top_k]


# ---------------------------------------------------------------------------
# 3. Reranking Retrieved Chunks
# ---------------------------------------------------------------------------
def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"\b[a-zA-Z0-9]{3,}\b", text.lower()))


def rerank_chunks(
    query: str,
    chunks: list[dict[str, Any]],
    top_k: int = TOP_K,
) -> list[dict[str, Any]]:
    """
    Lightweight lexical + semantic reranker that boosts chunks with high query
    term coverage and exact phrase matches.
    """
    if not chunks:
        return []

    query_tokens = _tokenize(query)
    query_lower = query.strip().lower()

    reranked: list[dict[str, Any]] = []
    for chunk in chunks:
        text_lower = chunk["text"].lower()
        chunk_tokens = _tokenize(chunk["text"])

        overlap_ratio = (
            len(query_tokens & chunk_tokens) / len(query_tokens)
            if query_tokens
            else 0.0
        )
        exact_phrase_bonus = 0.10 if query_lower in text_lower else 0.0
        base_score = float(chunk.get("similarity", 0.0))

        rerank_score = min(
            1.0, 0.70 * base_score + 0.25 * overlap_ratio + exact_phrase_bonus
        )

        updated = dict(chunk)
        updated["rerank_score"] = round(rerank_score, 4)
        updated["similarity"] = round(rerank_score, 4)
        reranked.append(updated)

    reranked.sort(key=lambda x: x["rerank_score"], reverse=True)
    return reranked[:top_k]


# ---------------------------------------------------------------------------
# 4. Query Transformation
# ---------------------------------------------------------------------------
def transform_query(query: str) -> str:
    """
    Rewrite or expand a user query into a clearer search query for retrieval.
    Falls back to the original query if the LLM call fails.
    """
    cleaned = query.strip()
    if len(cleaned.split()) >= 10:
        return cleaned

    prompt = (
        "Rewrite the following user question into a concise, self-contained "
        "search query optimized for document retrieval. Return ONLY the rewritten query.\n\n"
        f"Question: {cleaned}"
    )
    try:
        rewritten = call_ollama_text(
            user_prompt=prompt,
            system_prompt="You optimize search queries. Output only one concise query line.",
            temperature=0.0,
        )
        return rewritten.splitlines()[0].strip().strip('"') or cleaned
    except Exception:
        return cleaned


# ---------------------------------------------------------------------------
# 5. Conversation-Aware Retrieval
# ---------------------------------------------------------------------------
def rewrite_with_history(
    query: str, chat_history: list[dict[str, str]] | None
) -> str:
    """
    Resolve pronouns or follow-up references using the recent conversation turns.
    """
    if not chat_history:
        return query.strip()

    recent = chat_history[-4:]
    history_text = "\n".join(
        f"{turn['role'].capitalize()}: {turn['content']}"
        for turn in recent
        if turn.get("content")
    )
    if not history_text:
        return query.strip()

    prompt = (
        "Given the conversation history and the latest follow-up question, rewrite "
        "the follow-up into a standalone question with all pronouns resolved. "
        "If it is already standalone, return it unchanged. Output ONLY the question.\n\n"
        f"Conversation:\n{history_text}\n\n"
        f"Latest Question: {query.strip()}"
    )
    try:
        standalone = call_ollama_text(
            user_prompt=prompt,
            system_prompt="You rewrite follow-up questions into standalone questions.",
            temperature=0.0,
        )
        return standalone.splitlines()[0].strip().strip('"') or query.strip()
    except Exception:
        return query.strip()


# ---------------------------------------------------------------------------
# 6. Retrieval Evaluation
# ---------------------------------------------------------------------------
def evaluate_retrieval(
    query: str, retrieved_chunks: list[dict[str, Any]]
) -> dict[str, Any]:
    """Compute lightweight retrieval quality metrics for the current query."""
    if not retrieved_chunks:
        return {
            "chunks_retrieved": 0,
            "max_similarity": 0.0,
            "avg_similarity": 0.0,
            "unique_sources": 0,
            "keyword_coverage": 0.0,
        }

    scores = [float(c.get("similarity", 0.0)) for c in retrieved_chunks]
    sources = {
        c.get("metadata", {}).get("document_name", "unknown")
        for c in retrieved_chunks
    }

    query_tokens = _tokenize(query)
    combined_tokens = set()
    for c in retrieved_chunks:
        combined_tokens |= _tokenize(c["text"])

    coverage = (
        len(query_tokens & combined_tokens) / len(query_tokens)
        if query_tokens
        else 0.0
    )

    return {
        "chunks_retrieved": len(retrieved_chunks),
        "max_similarity": round(max(scores), 4),
        "avg_similarity": round(sum(scores) / len(scores), 4),
        "unique_sources": len(sources),
        "keyword_coverage": round(coverage, 4),
    }


# ---------------------------------------------------------------------------
# 7. Answer Quality Evaluation
# ---------------------------------------------------------------------------
def evaluate_answer(
    query: str,
    answer: str,
    retrieved_chunks: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Evaluate answer groundedness (evidence token overlap), citation presence,
    and query relevance.
    """
    if not retrieved_chunks:
        return {
            "groundedness_score": 1.0 if "could not find" in answer.lower() else 0.0,
            "has_citations": False,
            "answer_length_words": len(answer.split()),
        }

    context_tokens = set()
    for c in retrieved_chunks:
        context_tokens |= _tokenize(c["text"])

    answer_tokens = _tokenize(answer)
    groundedness = (
        len(answer_tokens & context_tokens) / len(answer_tokens)
        if answer_tokens
        else 0.0
    )

    # Check if the answer includes bracketed citation markers like [file.txt, Page 1]
    has_citations = bool(re.search(r"\[[^\]]+\]", answer))

    return {
        "groundedness_score": round(groundedness, 4),
        "has_citations": has_citations,
        "answer_length_words": len(answer.split()),
    }


# ---------------------------------------------------------------------------
# 8. Document Management
# ---------------------------------------------------------------------------
def get_managed_documents() -> list[dict[str, Any]]:
    """List documents currently indexed in ChromaDB."""
    return list_indexed_documents()


def delete_document_everywhere(document_name: str) -> dict[str, Any]:
    """Delete a document's chunks from ChromaDB and its file from data/documents/."""
    removed_chunks = delete_document_chunks(document_name)
    file_path = DOCUMENTS_DIR / document_name
    file_deleted = False
    if file_path.exists() and file_path.is_file():
        file_path.unlink()
        file_deleted = True

    return {
        "document_name": document_name,
        "chunks_removed": removed_chunks,
        "file_deleted": file_deleted,
    }


# ---------------------------------------------------------------------------
# 9. Duplicate Document Detection
# ---------------------------------------------------------------------------
def check_duplicate_document(file_path: Path) -> tuple[bool, str | None]:
    """
    Detect whether an identical file (by SHA-256 hash) is already indexed.

    Returns:
        (is_duplicate, existing_document_name)
    """
    if not file_path.exists() or not file_path.is_file():
        return False, None
    file_hash = compute_file_hash(file_path)
    existing_doc = has_file_hash(file_hash)
    return (existing_doc is not None), existing_doc
