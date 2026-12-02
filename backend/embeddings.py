"""
Embedding Generation Module (Phase 3 — Backend).

Uses Sentence Transformers (all-MiniLM-L6-v2) so both document chunks and
user queries are embedded into the exact same normalized vector space.
"""

from functools import lru_cache
from sentence_transformers import SentenceTransformer

from backend.config import EMBEDDING_MODEL


@lru_cache(maxsize=1)
def get_embedding_model(model_name: str = EMBEDDING_MODEL) -> SentenceTransformer:
    """Load and cache the SentenceTransformer model (offline-first if cached)."""
    try:
        return SentenceTransformer(model_name, local_files_only=True)
    except Exception:
        return SentenceTransformer(model_name)


def embed_texts(
    texts: list[str], model_name: str = EMBEDDING_MODEL
) -> list[list[float]]:
    """
    Convert a list of document chunks into L2-normalized embedding vectors.
    """
    if not texts:
        return []
    model = get_embedding_model(model_name)
    vectors = model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return vectors.tolist()


def embed_query(query: str, model_name: str = EMBEDDING_MODEL) -> list[float]:
    """
    Convert a single user question into an L2-normalized embedding vector.
    """
    cleaned = query.strip()
    if not cleaned:
        raise ValueError("Query text cannot be empty.")
    model = get_embedding_model(model_name)
    vector = model.encode(
        cleaned,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return vector.tolist()


if __name__ == "__main__":
    sample_vec = embed_query("What is overfitting in machine learning?")
    print(f"Model: {EMBEDDING_MODEL} | Embedding dimension: {len(sample_vec)}")
    print(f"First 5 values: {[round(x, 4) for x in sample_vec[:5]]}")
