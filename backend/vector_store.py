"""
Vector Database Module (Phase 4 — Backend).

Manages persistent ChromaDB storage for chunk embeddings, raw text, and
document metadata (document_name, page_number, chunk_id, file_hash).
"""

from typing import Any

import chromadb
from chromadb.api.models.Collection import Collection

from backend.config import CHROMA_COLLECTION_NAME, CHROMA_DB_DIR, TOP_K
from backend.knowledge_base import ensure_directories


def get_chroma_client() -> chromadb.PersistentClient:
    """Return a persistent ChromaDB client pointing to data/chroma_db/."""
    ensure_directories()
    return chromadb.PersistentClient(path=str(CHROMA_DB_DIR))


def get_collection(collection_name: str = CHROMA_COLLECTION_NAME) -> Collection:
    """Get or create the persistent ChromaDB collection with cosine distance."""
    client = get_chroma_client()
    return client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )


def add_chunks(
    chunks: list[dict[str, Any]],
    embeddings: list[list[float]],
    collection_name: str = CHROMA_COLLECTION_NAME,
) -> int:
    """Upsert document chunks, embeddings, and metadata into ChromaDB."""
    if not chunks:
        return 0
    if len(chunks) != len(embeddings):
        raise ValueError("Number of chunks must match number of embeddings.")

    collection = get_collection(collection_name)
    ids = [chunk["chunk_id"] for chunk in chunks]
    documents = [chunk["text"] for chunk in chunks]
    metadatas = [chunk["metadata"] for chunk in chunks]

    collection.upsert(
        ids=ids,
        embeddings=embeddings,
        documents=documents,
        metadatas=metadatas,
    )
    return len(chunks)


def query_similar(
    query_embedding: list[float],
    top_k: int = TOP_K,
    where: dict[str, Any] | None = None,
    collection_name: str = CHROMA_COLLECTION_NAME,
) -> list[dict[str, Any]]:
    """
    Perform semantic similarity search in ChromaDB and return normalized matches.
    """
    collection = get_collection(collection_name)
    total_count = collection.count()
    if total_count == 0:
        return []

    n_results = min(max(top_k, 1), total_count)
    query_kwargs: dict[str, Any] = {
        "query_embeddings": [query_embedding],
        "n_results": n_results,
        "include": ["documents", "metadatas", "distances"],
    }
    if where:
        query_kwargs["where"] = where

    raw = collection.query(**query_kwargs)
    ids = raw.get("ids", [[]])[0]
    docs = raw.get("documents", [[]])[0]
    metas = raw.get("metadatas", [[]])[0]
    dists = raw.get("distances", [[]])[0]

    results: list[dict[str, Any]] = []
    for chunk_id, text, meta, dist in zip(ids, docs, metas, dists):
        # ChromaDB cosine distance = 1 - cosine_similarity
        similarity = max(0.0, min(1.0, 1.0 - float(dist)))
        results.append(
            {
                "chunk_id": chunk_id,
                "text": text,
                "metadata": meta or {},
                "similarity": round(similarity, 4),
            }
        )
    return results


def get_all_chunks(
    where: dict[str, Any] | None = None,
    collection_name: str = CHROMA_COLLECTION_NAME,
) -> list[dict[str, Any]]:
    """Fetch all stored chunks and metadata (optionally filtered)."""
    collection = get_collection(collection_name)
    if collection.count() == 0:
        return []

    kwargs: dict[str, Any] = {"include": ["documents", "metadatas"]}
    if where:
        kwargs["where"] = where

    raw = collection.get(**kwargs)
    results: list[dict[str, Any]] = []
    for chunk_id, text, meta in zip(
        raw.get("ids", []),
        raw.get("documents", []),
        raw.get("metadatas", []),
    ):
        results.append(
            {
                "chunk_id": chunk_id,
                "text": text,
                "metadata": meta or {},
            }
        )
    return results


def has_file_hash(
    file_hash: str, collection_name: str = CHROMA_COLLECTION_NAME
) -> str | None:
    """
    Check whether a file with the given SHA-256 hash is already indexed.
    Returns the matching document_name if found, otherwise None.
    """
    matches = get_all_chunks(
        where={"file_hash": file_hash}, collection_name=collection_name
    )
    if matches:
        return str(matches[0]["metadata"].get("document_name", "unknown"))
    return None


def list_indexed_documents(
    collection_name: str = CHROMA_COLLECTION_NAME,
) -> list[dict[str, Any]]:
    """Aggregate indexed chunk counts and pages grouped by document_name."""
    all_chunks = get_all_chunks(collection_name=collection_name)
    grouped: dict[str, dict[str, Any]] = {}

    for chunk in all_chunks:
        meta = chunk["metadata"]
        doc_name = str(meta.get("document_name", "unknown"))
        page = int(meta.get("page_number", 1))
        if doc_name not in grouped:
            grouped[doc_name] = {
                "document_name": doc_name,
                "chunk_count": 0,
                "pages": set(),
                "file_hash": meta.get("file_hash", ""),
            }
        grouped[doc_name]["chunk_count"] += 1
        grouped[doc_name]["pages"].add(page)

    summary = []
    for item in sorted(grouped.values(), key=lambda x: x["document_name"]):
        summary.append(
            {
                "document_name": item["document_name"],
                "chunk_count": item["chunk_count"],
                "page_count": len(item["pages"]),
                "file_hash": item["file_hash"],
            }
        )
    return summary


def delete_document_chunks(
    document_name: str, collection_name: str = CHROMA_COLLECTION_NAME
) -> int:
    """Remove all indexed chunks belonging to a specific document."""
    collection = get_collection(collection_name)
    existing = collection.get(where={"document_name": document_name})
    ids = existing.get("ids", [])
    if ids:
        collection.delete(ids=ids)
    return len(ids)


def clear_collection(collection_name: str = CHROMA_COLLECTION_NAME) -> None:
    """Delete and recreate the ChromaDB collection."""
    client = get_chroma_client()
    try:
        client.delete_collection(name=collection_name)
    except Exception:
        pass
    get_collection(collection_name)
