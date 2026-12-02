# Domain-Specific RAG Chatbot

A modular, locally running Retrieval-Augmented Generation (RAG) chatbot structured into a **FastAPI Backend** and a **Gradio Frontend**. Built directly in Python without LangChain or high-level RAG orchestration frameworks.

## Project Overview

This application ingests domain-specific `.pdf` and `.txt` documents, stores normalized embeddings in a persistent local vector database, retrieves relevant context for user questions, and generates grounded answers with source references using a local LLM.

- **Default Domain:** AI & Machine Learning (configurable via `RAG_DOMAIN`)

## System Architecture

```text
┌──────────────────────────────────────────────────────────┐
│                 Gradio Frontend (frontend/)              │
│   Chat UI • Multi-File Upload • Sources • KB Controls    │
└───────────────────────────┬──────────────────────────────┘
                            │ HTTP (JSON / Multipart)
                            ▼
┌──────────────────────────────────────────────────────────┐
│                FastAPI Backend (backend/)                │
│  api.py ─► rag_pipeline.py ─► advanced_rag.py            │
│    ├── knowledge_base.py     (Domain config & discovery) │
│    ├── document_processor.py (PyMuPDF + TXT + chunking)  │
│    ├── embeddings.py         (all-MiniLM-L6-v2)          │
│    ├── vector_store.py       (Persistent ChromaDB)       │
│    ├── retriever.py          (Top-K + threshold filter)  │
│    └── llm_client.py         (Ollama Qwen 2.5 3B)        │
└──────────────────────────────────────────────────────────┘
```

## Technology Stack

- **Language:** Python 3.11
- **LLM Runtime & Model:** Ollama (`qwen2.5:3b`)
- **Embedding Framework & Model:** Sentence Transformers (`all-MiniLM-L6-v2`)
- **Vector Database:** ChromaDB (persistent cosine-space storage)
- **Document Processing:** PyMuPDF (`fitz`) + plain text loader
- **Backend API:** FastAPI + Uvicorn
- **Frontend UI:** Gradio

## Project Structure

```text
Domain-RAG-Chatbot/
├── backend/
│   ├── __init__.py
│   ├── config.py               # Environment & domain configuration
│   ├── knowledge_base.py       # Directory setup & file validation
│   ├── document_processor.py   # PDF/TXT extraction, cleaning, chunking
│   ├── embeddings.py           # Sentence Transformer embeddings
│   ├── vector_store.py         # Persistent ChromaDB operations
│   ├── retriever.py            # Semantic Top-K retrieval & thresholding
│   ├── llm_client.py           # Ollama Qwen 2.5 3B grounded prompting
│   ├── advanced_rag.py         # Hybrid search, rerank, rewrite, eval, dedup
│   ├── rag_pipeline.py         # End-to-end ingestion & query pipeline
│   └── api.py                  # FastAPI REST endpoints
├── frontend/
│   ├── __init__.py
│   └── app.py                  # Gradio web interface
├── data/
│   ├── documents/              # Source domain documents (.pdf, .txt)
│   └── chroma_db/              # Persistent ChromaDB files
├── tests/
│   └── test_rag.py             # End-to-end verification tests
├── .env.example
├── requirements.txt
├── run.py                      # Single-command launcher (backend + frontend)
└── README.md
```

## Installation Instructions

1. **Create & activate a virtual environment (recommended):**
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # Linux/macOS:
   source .venv/bin/activate
   ```
2. **Install Python dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
3. *(Optional)* Copy `.env.example` to `.env` to customize `RAG_DOMAIN`, `CHUNK_SIZE`, `TOP_K`, or `SIMILARITY_THRESHOLD`.

## Ollama Setup

1. Install Ollama from [ollama.com](https://ollama.com) and ensure the Ollama service is running.
2. Pull the local LLM:
   ```bash
   ollama pull qwen2.5:3b
   ```

## Execution Instructions

### Option 1: Single Command (Recommended)
Starts the FastAPI backend and Gradio frontend together:
```bash
python run.py
```
Then open `http://127.0.0.1:7860` in your browser.

### Option 2: Run Backend and Frontend Separately
Terminal 1 (Backend API at `http://127.0.0.1:8000`):
```bash
uvicorn backend.api:app --host 127.0.0.1 --port 8000
```
Terminal 2 (Gradio UI at `http://127.0.0.1:7860`):
```bash
python -m frontend.app
```

### Run Verification Tests
```bash
python -m tests.test_rag
```

## RAG Workflow

1. **Ingestion:** Uploaded or existing `.pdf`/`.txt` files are validated, cleaned, and split into overlapping chunks with `document_name`, `page_number`, `chunk_id`, and `file_hash` metadata.
2. **Embedding & Storage:** Each chunk is embedded with `all-MiniLM-L6-v2` and stored persistently in `data/chroma_db/`.
3. **Retrieval:** User questions are embedded with the same model and matched against ChromaDB (`Top-K` + `SIMILARITY_THRESHOLD`).
4. **Grounded Generation:** Retrieved chunks are injected into a strict grounding prompt for `qwen2.5:3b` via Ollama, producing an answer with inline `[Document, Page X]` citations—or clearly stating when no supporting context exists.

## Features

### Core Features
- Multi-document `.pdf` and `.txt` upload via the Gradio UI
- Persistent local knowledge base across restarts
- Grounded answers with source snippets, page numbers, and similarity scores
- Automatic refusal when questions fall outside the knowledge base

### Advanced Features (`backend/advanced_rag.py`)
1. Metadata filtering by document name
2. Hybrid search (dense semantic similarity + TF-IDF keyword matching)
3. Chunk reranking (semantic + lexical overlap + exact phrase boost)
4. Query transformation via local LLM
5. Conversation-aware query rewriting for follow-up questions
6. Retrieval evaluation metrics (chunk count, max/avg similarity, keyword coverage)
7. Answer quality evaluation metrics (groundedness score, citation check)
8. Document management (list indexed chunks/pages, delete documents)
9. SHA-256 duplicate document detection

## Future Improvements

- Support additional formats (DOCX, Markdown, HTML)
- Token-by-token streaming responses in the Gradio UI
- Cross-encoder neural reranking model option
