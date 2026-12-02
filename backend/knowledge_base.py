"""
Knowledge Base Manager (Phase 1 — Backend).

Handles directory initialization, document discovery, and file validation
(supported extensions, missing files, and empty files) for the configured domain.
"""

from pathlib import Path
from typing import Any

from backend.config import (
    CHROMA_DB_DIR,
    DOCUMENTS_DIR,
    RAG_DOMAIN,
    SUPPORTED_EXTENSIONS,
)


def ensure_directories() -> None:
    """Create the knowledge base and vector store directories if they do not exist."""
    DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
    CHROMA_DB_DIR.mkdir(parents=True, exist_ok=True)


def validate_document(file_path: Path) -> tuple[bool, str]:
    """
    Check whether a file is valid for ingestion into the knowledge base.

    Returns:
        (is_valid, reason)
    """
    if not file_path.exists():
        return False, "File does not exist."
    if not file_path.is_file():
        return False, "Path is not a regular file."

    ext = file_path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        return False, f"Unsupported file type '{ext}'. Supported: {SUPPORTED_EXTENSIONS}"

    if file_path.stat().st_size == 0:
        return False, "File is empty (0 bytes)."

    return True, "Valid"


def list_documents(docs_dir: Path | None = None) -> list[dict[str, Any]]:
    """
    Scan the knowledge base directory and return metadata and validation status
    for each file found.
    """
    target_dir = docs_dir or DOCUMENTS_DIR
    ensure_directories()

    documents: list[dict[str, Any]] = []
    for path in sorted(target_dir.iterdir()):
        # Ignore hidden files such as .gitkeep
        if path.name.startswith("."):
            continue
        is_valid, reason = validate_document(path)
        size_bytes = path.stat().st_size if path.is_file() else 0
        documents.append(
            {
                "name": path.name,
                "path": path,
                "extension": path.suffix.lower(),
                "size_bytes": size_bytes,
                "is_valid": is_valid,
                "status": reason,
            }
        )
    return documents


def get_kb_summary(docs_dir: Path | None = None) -> dict[str, Any]:
    """Return an overview of the current knowledge base state."""
    docs = list_documents(docs_dir)
    valid_docs = [d for d in docs if d["is_valid"]]
    invalid_docs = [d for d in docs if not d["is_valid"]]

    return {
        "domain": RAG_DOMAIN,
        "documents_dir": str(docs_dir or DOCUMENTS_DIR),
        "chroma_db_dir": str(CHROMA_DB_DIR),
        "supported_extensions": SUPPORTED_EXTENSIONS,
        "total_files": len(docs),
        "valid_count": len(valid_docs),
        "invalid_count": len(invalid_docs),
        "total_valid_bytes": sum(d["size_bytes"] for d in valid_docs),
        "documents": docs,
    }


if __name__ == "__main__":
    summary = get_kb_summary()
    print("=" * 60)
    print(f"Knowledge Base Summary — Domain: {summary['domain']}")
    print("=" * 60)
    print(f"Documents Directory : {summary['documents_dir']}")
    print(f"Vector DB Directory : {summary['chroma_db_dir']}")
    print(f"Supported Formats   : {', '.join(summary['supported_extensions'])}")
    print(
        f"Files Found         : {summary['total_files']} "
        f"({summary['valid_count']} valid, {summary['invalid_count']} invalid)"
    )
    print("-" * 60)

    if not summary["documents"]:
        print("No documents found. Add .pdf or .txt files to data/documents/.")
    else:
        for doc in summary["documents"]:
            flag = "OK" if doc["is_valid"] else "SKIP"
            print(
                f"[{flag}] {doc['name']} "
                f"({doc['size_bytes']} bytes) — {doc['status']}"
            )
    print("=" * 60)
