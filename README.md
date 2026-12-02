# Domain-Specific RAG Chatbot

A modular, locally running Retrieval-Augmented Generation (RAG) chatbot built using Python, FastAPI, and Gradio.

## Overview

The chatbot processes domain-specific PDF and TXT documents, stores their embeddings in ChromaDB, retrieves relevant information, and generates context-grounded answers using a local LLM.

## Technology Stack

- **Language:** Python 3.11
- **LLM:** Ollama – Qwen 2.5 3B
- **Embeddings:** Sentence Transformers – all-MiniLM-L6-v2
- **Vector Database:** ChromaDB
- **Document Processing:** PyMuPDF
- **Backend:** FastAPI
- **Frontend:** Gradio

## RAG Workflow

1. **Document Processing:** Extract, clean, and split PDF/TXT documents into chunks.
2. **Embedding:** Convert chunks into vector embeddings.
3. **Storage:** Store embeddings and metadata in ChromaDB.
4. **Retrieval:** Find relevant chunks using semantic search.
5. **Generation:** Pass retrieved context to the local LLM to generate grounded answers with source references.

## Features

- Multi-document PDF and TXT upload
- Persistent local vector database
- Semantic search with relevance filtering
- Source references with document names and page numbers
- Context-grounded answers with unsupported-question handling
- Document management and duplicate detection
- Hybrid search, reranking, and query rewriting
- Conversation-aware retrieval
- Retrieval and answer evaluation
