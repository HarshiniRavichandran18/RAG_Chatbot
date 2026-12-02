"""
Retrieval System Module (Phase 5 — Backend).

Converts user questions into embeddings, retrieves Top-K chunks from ChromaDB,
supports optional metadata filtering, and flags out-of-knowledge-base queries
when similarity falls below the configured threshold.
"""

from typing import Any

from backend.config import SIMILARITY_THRESHOLD, TOP_K
from backend.embeddings import embed_query
from backend.vector_store import query_similar


def retrieve_context(
    query: str,
    top_k: int = TOP_K,
    similarity_threshold: float = SIMILARITY_THRESHOLD,
    document_filter: str | None = None,
) -> dict[str, Any]:
    """
    Retrieve the most relevant chunks for a user question.
    """
    if not query or not query.strip():
        raise ValueError("Question cannot be empty.")

    query_vec = embed_query(query)
    where_filter = {"document_name": document_filter} if document_filter else None

    raw_matches = query_similar(
        query_embedding=query_vec,
        top_k=top_k,
        where=where_filter,
    )

    filtered = [
        match for match in raw_matches if match["similarity"] >= similarity_threshold
    ]
    top_sim = raw_matches[0]["similarity"] if raw_matches else 0.0

    return {
        "query": query.strip(),
        "results": filtered,
        "raw_count": len(raw_matches),
        "has_relevant_context": len(filtered) > 0,
        "top_similarity": top_sim,
    }
