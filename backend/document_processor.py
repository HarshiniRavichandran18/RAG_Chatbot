"""
Document Processing Module (Phase 2 — Backend).

Loads PDF (via PyMuPDF) and TXT files, cleans extracted text while preserving
paragraphs, and splits text into overlapping chunks with full metadata.
"""

import hashlib
import re
from pathlib import Path
from typing import Any

import pymupdf

from backend.config import CHUNK_OVERLAP, CHUNK_SIZE
from backend.knowledge_base import list_documents, validate_document


def compute_file_hash(file_path: Path) -> str:
    """Compute a SHA-256 hash of a file's bytes for duplicate detection."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            hasher.update(block)
    return hasher.hexdigest()


def clean_text(text: str) -> str:
    """
    Normalize whitespace while preserving meaningful paragraph boundaries.
    """
    if not text:
        return ""

    # Normalize Windows/old-Mac line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Collapse spaces/tabs within each line and strip line edges
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]

    # Rejoin lines and collapse 3+ consecutive newlines into double-newline paragraphs
    cleaned = "\n".join(lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def load_txt(file_path: Path) -> list[dict[str, Any]]:
    """Load a plain text file and return a single-page record."""
    try:
        raw_text = file_path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        raw_text = file_path.read_text(encoding="latin-1", errors="replace")

    cleaned = clean_text(raw_text)
    if not cleaned:
        raise ValueError(f"TXT file '{file_path.name}' contains no readable text.")

    return [
        {
            "text": cleaned,
            "document_name": file_path.name,
            "page_number": 1,
        }
    ]


def load_pdf(file_path: Path) -> list[dict[str, Any]]:
    """Extract cleaned text per page from a PDF using PyMuPDF."""
    pages: list[dict[str, Any]] = []
    try:
        with pymupdf.open(file_path) as doc:
            if doc.page_count == 0:
                raise ValueError(f"PDF file '{file_path.name}' has 0 pages.")

            for page_index in range(doc.page_count):
                page = doc.load_page(page_index)
                raw_text = page.get_text("text")
                cleaned = clean_text(raw_text)
                if cleaned:
                    pages.append(
                        {
                            "text": cleaned,
                            "document_name": file_path.name,
                            "page_number": page_index + 1,
                        }
                    )
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Failed to read PDF '{file_path.name}': {exc}") from exc

    if not pages:
        raise ValueError(
            f"PDF file '{file_path.name}' contains no extractable text."
        )
    return pages


def load_document(file_path: Path) -> list[dict[str, Any]]:
    """Validate and load a supported document (.pdf or .txt)."""
    is_valid, reason = validate_document(file_path)
    if not is_valid:
        raise ValueError(f"Invalid document '{file_path.name}': {reason}")

    ext = file_path.suffix.lower()
    if ext == ".pdf":
        return load_pdf(file_path)
    if ext == ".txt":
        return load_txt(file_path)

    raise ValueError(f"Unsupported extension: {ext}")


def chunk_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[str]:
    """
    Split text into overlapping chunks, preferring paragraph or word boundaries.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_size.")

    text = clean_text(text)
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    chunks: list[str] = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = min(start + chunk_size, text_len)

        # Prefer breaking at a paragraph or word boundary when not at the end
        if end < text_len:
            paragraph_break = text.rfind("\n\n", start + chunk_size // 2, end)
            if paragraph_break != -1:
                end = paragraph_break
            else:
                space_break = text.rfind(" ", start + chunk_size // 2, end)
                if space_break != -1:
                    end = space_break

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= text_len:
            break

        # Advance with configured overlap, guaranteeing forward progress
        next_start = end - chunk_overlap
        start = next_start if next_start > start else end

    return chunks


def process_document(
    file_path: Path,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[dict[str, Any]]:
    """
    Load, clean, and chunk a document while preserving source metadata.
    """
    pages = load_document(file_path)
    file_hash = compute_file_hash(file_path)
    all_chunks: list[dict[str, Any]] = []
    running_index = 0

    for page_record in pages:
        page_chunks = chunk_text(
            page_record["text"],
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        for text_piece in page_chunks:
            chunk_id = (
                f"{page_record['document_name']}::p{page_record['page_number']}::c{running_index}"
            )
            all_chunks.append(
                {
                    "chunk_id": chunk_id,
                    "text": text_piece,
                    "metadata": {
                        "document_name": page_record["document_name"],
                        "page_number": page_record["page_number"],
                        "chunk_id": chunk_id,
                        "chunk_index": running_index,
                        "file_hash": file_hash,
                    },
                }
            )
            running_index += 1

    return all_chunks


def process_directory(
    docs_dir: Path | None = None,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """
    Process all valid documents in the knowledge base directory.

    Returns:
        (chunks, skipped_files)
    """
    chunks: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []

    for doc_info in list_documents(docs_dir):
        if not doc_info["is_valid"]:
            skipped.append({"name": doc_info["name"], "reason": doc_info["status"]})
            continue
        try:
            doc_chunks = process_document(
                doc_info["path"],
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
            chunks.extend(doc_chunks)
        except Exception as exc:
            skipped.append({"name": doc_info["name"], "reason": str(exc)})

    return chunks, skipped


if __name__ == "__main__":
    all_chunks, skipped = process_directory()
    print(f"Processed chunks: {len(all_chunks)} | Skipped files: {len(skipped)}")
    for c in all_chunks[:3]:
        meta = c["metadata"]
        print(
            f"- {meta['chunk_id']} (page {meta['page_number']}, "
            f"{len(c['text'])} chars): {c['text'][:90]}..."
        )
