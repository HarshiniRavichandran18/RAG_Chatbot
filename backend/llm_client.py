"""
LLM Integration Module (Phase 6 — Backend).

Connects to local Ollama (Qwen 2.5 3B), constructs strictly grounded prompts
from retrieved chunks, prevents unsupported hallucinations, and cites sources.
"""

from typing import Any

import ollama

from backend.config import OLLAMA_HOST, OLLAMA_MODEL, RAG_DOMAIN


def _get_ollama_client() -> ollama.Client:
    return ollama.Client(host=OLLAMA_HOST)


NO_CONTEXT_MESSAGE = (
    "I could not find relevant information in the uploaded knowledge base "
    "to answer that question. Please try rephrasing or upload a document "
    "covering this topic."
)


def build_rag_prompt(
    query: str,
    contexts: list[dict[str, Any]],
    domain: str = RAG_DOMAIN,
    chat_history: list[dict[str, str]] | None = None,
) -> list[dict[str, str]]:
    """
    Build structured chat messages containing system instructions, recent
    conversation history, retrieved context blocks, and the user question.
    """
    context_blocks = []
    for idx, item in enumerate(contexts, start=1):
        meta = item.get("metadata", {})
        doc_name = meta.get("document_name", "Unknown")
        page = meta.get("page_number", 1)
        score = item.get("similarity", 0.0)
        context_blocks.append(
            f"[Source {idx}: {doc_name}, Page {page}, Relevance: {score:.2f}]\n"
            f"{item['text']}"
        )

    formatted_context = "\n\n---\n\n".join(context_blocks)

    system_prompt = (
        f"You are a helpful domain-specific assistant specializing in {domain}.\n"
        "Answer the user's question using ONLY the provided context passages.\n"
        "Rules:\n"
        "1. Do NOT invent facts or rely on outside knowledge not present in the context.\n"
        "2. If the context does not contain enough information to answer the question, "
        "explicitly state that the knowledge base does not cover it.\n"
        "3. Cite your sources inline using the format [Document Name, Page X].\n"
        "4. Be concise, clear, and accurate."
    )

    messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]

    # Keep only the most recent 3 user/assistant turns to preserve context cleanly
    if chat_history:
        for turn in chat_history[-6:]:
            role = turn.get("role")
            content = turn.get("content", "")
            if role in ("user", "assistant") and content:
                messages.append({"role": role, "content": content})

    user_message = (
        f"Retrieved Context:\n{formatted_context}\n\n"
        f"User Question: {query}\n\n"
        "Grounded Answer:"
    )
    messages.append({"role": "user", "content": user_message})
    return messages


def call_ollama_text(
    user_prompt: str,
    system_prompt: str = "You are a helpful assistant.",
    model: str = OLLAMA_MODEL,
    temperature: float = 0.1,
) -> str:
    """Send a lightweight text completion request to local Ollama."""
    try:
        client = _get_ollama_client()
        response = client.chat(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            options={"temperature": temperature},
        )
        return response["message"]["content"].strip()
    except Exception as exc:
        raise RuntimeError(
            f"Ollama request failed for model '{model}'. "
            f"Ensure Ollama is running and run 'ollama pull {model}'. Details: {exc}"
        ) from exc


def generate_answer(
    query: str,
    contexts: list[dict[str, Any]],
    chat_history: list[dict[str, str]] | None = None,
    domain: str = RAG_DOMAIN,
    model: str = OLLAMA_MODEL,
) -> str:
    """
    Generate a grounded answer from retrieved chunks using Ollama Qwen 2.5 3B.
    """
    if not contexts:
        return NO_CONTEXT_MESSAGE

    messages = build_rag_prompt(
        query=query,
        contexts=contexts,
        domain=domain,
        chat_history=chat_history,
    )
    try:
        client = _get_ollama_client()
        response = client.chat(
            model=model,
            messages=messages,
            options={"temperature": 0.2},
        )
        return response["message"]["content"].strip()
    except Exception as exc:
        raise RuntimeError(
            f"Failed to generate answer with Ollama model '{model}'. "
            f"Ensure Ollama is running and '{model}' is pulled. Details: {exc}"
        ) from exc
