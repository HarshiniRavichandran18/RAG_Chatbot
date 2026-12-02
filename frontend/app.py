"""
Gradio Frontend Application (Phase 8 — Frontend).

Communicates with the FastAPI backend over HTTP to provide:
- Interactive chat with source citations and loading indicators
- Multi-document upload with ingestion & duplicate status
- Document management and knowledge-base overview
- Configurable retrieval and Advanced RAG controls
"""

import os
from pathlib import Path
from typing import Any

import gradio as gr
import requests

from backend.config import (
    BACKEND_HOST,
    BACKEND_PORT,
    FRONTEND_PORT,
    RAG_DOMAIN,
    SIMILARITY_THRESHOLD,
    TOP_K,
)

BACKEND_URL = os.getenv("BACKEND_URL", f"http://{BACKEND_HOST}:{BACKEND_PORT}")

_HTTP = requests.Session()
_HTTP.trust_env = False


def _fetch_kb_info() -> dict[str, Any]:
    """Fetch current knowledge base metadata and indexed documents from backend."""
    resp = _HTTP.get(f"{BACKEND_URL}/kb/info", timeout=15)
    resp.raise_for_status()
    return resp.json()


def refresh_kb_state() -> tuple[str, list[list[Any]], Any, Any]:
    """Refresh KB banner, documents table, and dropdown choices."""
    try:
        info = _fetch_kb_info()
        docs = info.get("indexed_documents", [])
        doc_names = [d["document_name"] for d in docs]

        banner = (
            f"**Domain:** {info['domain']} | "
            f"**LLM:** `{info['llm_model']}` | "
            f"**Embeddings:** `{info['embedding_model']}` | "
            f"**Indexed Documents:** {len(docs)} ({info['total_chunks']} chunks)"
        )
        rows = [
            [d["document_name"], d["chunk_count"], d["page_count"]] for d in docs
        ]
        filter_update = gr.update(
            choices=["All Documents"] + doc_names, value="All Documents"
        )
        delete_update = gr.update(
            choices=doc_names, value=doc_names[0] if doc_names else None
        )
        return banner, rows, filter_update, delete_update
    except Exception as exc:
        err = f"**Backend connection error:** `{exc}`"
        return (
            err,
            [],
            gr.update(choices=["All Documents"], value="All Documents"),
            gr.update(choices=[], value=None),
        )


def handle_upload(files: list[str] | None) -> tuple[str, str, list[list[Any]], Any, Any]:
    """Upload one or more PDF/TXT files to the backend for ingestion."""
    if not files:
        banner, rows, f_upd, d_upd = refresh_kb_state()
        return "Please select at least one `.pdf` or `.txt` file.", banner, rows, f_upd, d_upd

    opened_files = []
    try:
        multipart = []
        for file_path in files:
            path_obj = Path(file_path)
            fh = path_obj.open("rb")
            opened_files.append(fh)
            multipart.append(("files", (path_obj.name, fh)))

        resp = _HTTP.post(
            f"{BACKEND_URL}/documents/upload",
            files=multipart,
            timeout=180,
        )
        resp.raise_for_status()
        data = resp.json()

        lines = []
        for item in data.get("results", []):
            status = item["status"].upper()
            lines.append(f"- **[{status}]** `{item['document_name']}`: {item['message']}")
        status_md = "\n".join(lines) if lines else "No files processed."
    except Exception as exc:
        status_md = f"**Upload failed:** {exc}"
    finally:
        for fh in opened_files:
            fh.close()

    banner, rows, f_upd, d_upd = refresh_kb_state()
    return status_md, banner, rows, f_upd, d_upd


def handle_delete(doc_name: str | None) -> tuple[str, str, list[list[Any]], Any, Any]:
    """Delete a selected document from both disk and ChromaDB via the backend."""
    if not doc_name:
        banner, rows, f_upd, d_upd = refresh_kb_state()
        return "Select a document to delete.", banner, rows, f_upd, d_upd

    try:
        resp = _HTTP.delete(f"{BACKEND_URL}/documents/{doc_name}", timeout=30)
        resp.raise_for_status()
        res = resp.json()
        msg = (
            f"Deleted `{res['document_name']}` "
            f"({res['chunks_removed']} chunks removed)."
        )
    except Exception as exc:
        msg = f"**Delete failed:** {exc}"

    banner, rows, f_upd, d_upd = refresh_kb_state()
    return msg, banner, rows, f_upd, d_upd


def _format_sources_markdown(sources: list[dict[str, Any]]) -> str:
    if not sources:
        return "_No supporting document chunks met the similarity threshold._"

    parts = []
    for idx, src in enumerate(sources, start=1):
        parts.append(
            f"**{idx}. {src['document_name']}** (Page {src['page_number']}, "
            f"Score: `{src['similarity']:.2f}`)\n"
            f"> {src['snippet']}..."
        )
    return "\n\n".join(parts)


def _format_metrics_markdown(data: dict[str, Any]) -> str:
    lines = [f"- **Response Time:** `{data.get('response_time_sec', 0)}s`"]
    if data.get("effective_query") and data["effective_query"] != data.get("question"):
        lines.append(f"- **Rewritten Query:** `{data['effective_query']}`")

    ev = data.get("evaluation")
    if ev:
        ret = ev.get("retrieval", {})
        ans = ev.get("answer", {})
        lines.append(
            f"- **Retrieval Eval:** {ret.get('chunks_retrieved', 0)} chunks | "
            f"Max Sim `{ret.get('max_similarity', 0):.2f}` | "
            f"Avg Sim `{ret.get('avg_similarity', 0):.2f}` | "
            f"Keyword Coverage `{ret.get('keyword_coverage', 0):.2f}`"
        )
        lines.append(
            f"- **Answer Eval:** Groundedness `{ans.get('groundedness_score', 0):.2f}` | "
            f"Citations Present `{ans.get('has_citations', False)}` | "
            f"Words `{ans.get('answer_length_words', 0)}`"
        )
    return "\n".join(lines)


def handle_chat(
    user_message: str,
    history: list[dict[str, str]],
    top_k: int,
    threshold: float,
    doc_filter: str,
    use_hybrid: bool,
    use_rerank: bool,
    use_query_rewrite: bool,
    use_conv_context: bool,
    run_eval: bool,
) -> tuple[str, list[dict[str, str]], str, str]:
    """Send a question to the backend /chat endpoint and update UI panels."""
    history = history or []
    cleaned = (user_message or "").strip()
    if not cleaned:
        return "", history, "_Enter a question to search the knowledge base._", ""

    payload = {
        "question": cleaned,
        "chat_history": history,
        "top_k": int(top_k),
        "similarity_threshold": float(threshold),
        "document_filter": None if doc_filter == "All Documents" else doc_filter,
        "use_hybrid": use_hybrid,
        "use_rerank": use_rerank,
        "use_query_rewrite": use_query_rewrite,
        "use_conversation_context": use_conv_context,
        "run_eval": run_eval,
    }

    try:
        resp = _HTTP.post(f"{BACKEND_URL}/chat", json=payload, timeout=120)
        if resp.status_code != 200:
            detail = resp.json().get("detail", resp.text)
            raise RuntimeError(detail)
        data = resp.json()

        answer = data["answer"]
        sources_md = _format_sources_markdown(data.get("sources", []))
        metrics_md = _format_metrics_markdown(data)

        updated_history = history + [
            {"role": "user", "content": cleaned},
            {"role": "assistant", "content": answer},
        ]
        return "", updated_history, sources_md, metrics_md
    except Exception as exc:
        err_msg = f"Error: {exc}"
        updated_history = history + [
            {"role": "user", "content": cleaned},
            {"role": "assistant", "content": err_msg},
        ]
        return "", updated_history, f"**Error:** {exc}", ""


def clear_conversation() -> tuple[list[dict[str, str]], str, str]:
    return [], "_Conversation cleared._", ""


def build_ui() -> gr.Blocks:
    """Build the Gradio interface."""
    with gr.Blocks(title=f"{RAG_DOMAIN} — RAG Chatbot") as demo:
        gr.Markdown(f"# Domain-Specific RAG Chatbot ({RAG_DOMAIN})")
        kb_banner = gr.Markdown("Connecting to backend...")

        with gr.Tabs():
            with gr.Tab("Chat"):
                with gr.Row():
                    with gr.Column(scale=3):
                        chatbot = gr.Chatbot(
                            label="Conversation",
                            height=460,
                        )
                        with gr.Row():
                            msg_input = gr.Textbox(
                                placeholder="Ask a question about your uploaded documents...",
                                show_label=False,
                                scale=4,
                            )
                            send_btn = gr.Button("Send", variant="primary", scale=1)
                        clear_btn = gr.Button("Clear Conversation")

                    with gr.Column(scale=2):
                        gr.Markdown("### Source References")
                        sources_panel = gr.Markdown(
                            "_Ask a question to view retrieved source passages._"
                        )
                        metrics_panel = gr.Markdown("")

                        with gr.Accordion("Retrieval & Advanced RAG Settings", open=False):
                            doc_filter = gr.Dropdown(
                                label="Filter by Document",
                                choices=["All Documents"],
                                value="All Documents",
                            )
                            top_k_slider = gr.Slider(
                                minimum=1, maximum=8, step=1, value=TOP_K, label="Top-K Chunks"
                            )
                            threshold_slider = gr.Slider(
                                minimum=0.0,
                                maximum=0.9,
                                step=0.05,
                                value=SIMILARITY_THRESHOLD,
                                label="Similarity Threshold",
                            )
                            use_hybrid = gr.Checkbox(
                                label="Hybrid Search (Semantic + Keyword)", value=False
                            )
                            use_rerank = gr.Checkbox(
                                label="Rerank Retrieved Chunks", value=False
                            )
                            use_query_rewrite = gr.Checkbox(
                                label="Query Transformation", value=False
                            )
                            use_conv_context = gr.Checkbox(
                                label="Conversation-Aware Retrieval", value=True
                            )
                            run_eval = gr.Checkbox(
                                label="Show Retrieval & Answer Evaluation", value=True
                            )

            with gr.Tab("Knowledge Base & Upload"):
                gr.Markdown(
                    "Upload `.pdf` or `.txt` documents. Duplicates (matching SHA-256 hash) "
                    "are detected automatically."
                )
                file_upload = gr.File(
                    label="Select Documents",
                    file_count="multiple",
                    file_types=[".pdf", ".txt"],
                )
                upload_btn = gr.Button("Upload & Index Documents", variant="primary")
                upload_status = gr.Markdown("")

                gr.Markdown("### Indexed Documents")
                docs_table = gr.Dataframe(
                    headers=["Document Name", "Chunks", "Pages"],
                    datatype=["str", "number", "number"],
                    interactive=False,
                )
                with gr.Row():
                    delete_dropdown = gr.Dropdown(
                        label="Document to Delete", choices=[]
                    )
                    delete_btn = gr.Button("Delete Document", variant="stop")
                    refresh_btn = gr.Button("Refresh Knowledge Base")

        chat_inputs = [
            msg_input,
            chatbot,
            top_k_slider,
            threshold_slider,
            doc_filter,
            use_hybrid,
            use_rerank,
            use_query_rewrite,
            use_conv_context,
            run_eval,
        ]
        chat_outputs = [msg_input, chatbot, sources_panel, metrics_panel]

        send_btn.click(handle_chat, inputs=chat_inputs, outputs=chat_outputs)
        msg_input.submit(handle_chat, inputs=chat_inputs, outputs=chat_outputs)
        clear_btn.click(
            clear_conversation,
            outputs=[chatbot, sources_panel, metrics_panel],
        )

        upload_btn.click(
            handle_upload,
            inputs=[file_upload],
            outputs=[upload_status, kb_banner, docs_table, doc_filter, delete_dropdown],
        )
        delete_btn.click(
            handle_delete,
            inputs=[delete_dropdown],
            outputs=[upload_status, kb_banner, docs_table, doc_filter, delete_dropdown],
        )
        refresh_btn.click(
            refresh_kb_state,
            outputs=[kb_banner, docs_table, doc_filter, delete_dropdown],
        )

        demo.load(
            refresh_kb_state,
            outputs=[kb_banner, docs_table, doc_filter, delete_dropdown],
        )

    return demo


def main() -> None:
    ui = build_ui()
    ui.launch(
        server_name="127.0.0.1",
        server_port=FRONTEND_PORT,
        theme=gr.themes.Soft(),
        show_error=True,
    )


if __name__ == "__main__":
    main()
