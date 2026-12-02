"""
End-to-End Verification Suite for the Domain-Specific RAG Chatbot.

Covers document edge cases, PDF + TXT ingestion, duplicate detection,
persistence, grounded & out-of-scope Q&A, advanced RAG features, and FastAPI endpoints.
"""

import tempfile
from pathlib import Path

from fastapi.testclient import TestClient
from reportlab.pdfgen import canvas

from backend.advanced_rag import (
    check_duplicate_document,
    delete_document_everywhere,
    evaluate_answer,
    evaluate_retrieval,
    hybrid_search,
    rerank_chunks,
    rewrite_with_history,
    transform_query,
)
from backend.api import app
from backend.document_processor import process_document
from backend.knowledge_base import validate_document
from backend.rag_pipeline import ask_question, ingest_all_documents, ingest_file
from backend.vector_store import get_collection, list_indexed_documents


def _create_sample_pdf(path: Path, pages_text: list[str]) -> None:
    """Create a multi-page PDF file for testing PyMuPDF ingestion."""
    c = canvas.Canvas(str(path))
    for page_text in pages_text:
        text_obj = c.beginText(40, 750)
        for line in page_text.splitlines():
            text_obj.textLine(line)
        c.drawText(text_obj)
        c.showPage()
    c.save()


def run_tests() -> None:
    print("1. Testing validation edge cases (empty, corrupted, unsupported)...")
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        empty_txt = tmp_dir / "empty.txt"
        empty_txt.write_text("", encoding="utf-8")
        assert validate_document(empty_txt)[0] is False

        bad_ext = tmp_dir / "notes.docx"
        bad_ext.write_text("hello", encoding="utf-8")
        assert validate_document(bad_ext)[0] is False

        corrupt_pdf = tmp_dir / "corrupt.pdf"
        corrupt_pdf.write_bytes(b"not a valid pdf")
        try:
            process_document(corrupt_pdf)
            raise AssertionError("Expected ValueError for corrupt PDF")
        except ValueError:
            pass

        sample_pdf = tmp_dir / "neural_networks_sample.pdf"
        _create_sample_pdf(
            sample_pdf,
            [
                "Neural Networks and Backpropagation\nBackpropagation computes gradients of the loss function with respect to network weights using the chain rule.",
                "Dropout Regularization\nDropout randomly zeroes a fraction of neuron activations during training to reduce overfitting.",
            ],
        )

        print("2. Ingesting sample TXT files and temporary test PDF...")
        ingest_summary = ingest_all_documents(skip_duplicates=True)
        print("   Base ingestion:", ingest_summary["total_chunks_added"], "chunks added")

        pdf_res = ingest_file(sample_pdf, skip_duplicates=True, copy_to_kb=False)
        assert pdf_res["status"] == "success" and pdf_res["chunks_added"] >= 2

        print("3. Testing duplicate detection...")
        is_dup, existing = check_duplicate_document(sample_pdf)
        assert is_dup is True and existing == "neural_networks_sample.pdf"
        dup_res = ingest_file(sample_pdf, skip_duplicates=True, copy_to_kb=False)
        assert dup_res["status"] == "duplicate"

    print("4. Testing explicit-answer, multi-document, and out-of-scope queries...")
    q1 = ask_question(
        "What is overfitting and how can it be prevented?",
        run_eval=True,
    )
    print("   Q1 answer:", q1["answer"][:140], "...")
    print("   Q1 sources:", [(s["document_name"], s["page_number"]) for s in q1["sources"]])
    assert len(q1["sources"]) >= 1
    assert q1["evaluation"]["retrieval"]["chunks_retrieved"] >= 1

    q_pdf = ask_question(
        "How does backpropagation compute gradients?",
        document_filter="neural_networks_sample.pdf",
    )
    print("   Q_PDF sources:", [(s["document_name"], s["page_number"]) for s in q_pdf["sources"]])
    assert all(s["document_name"] == "neural_networks_sample.pdf" for s in q_pdf["sources"])

    q_oos = ask_question("What is the recipe for chocolate chip cookies?")
    print("   Q_OOS answer:", q_oos["answer"])
    assert len(q_oos["sources"]) == 0
    assert "could not find" in q_oos["answer"].lower()

    print("5. Testing Advanced RAG features (hybrid, rerank, rewrite, eval)...")
    hybrid_hits = hybrid_search("self-attention transformer tokens", top_k=3)
    assert len(hybrid_hits) >= 1
    reranked = rerank_chunks("self-attention transformer", hybrid_hits, top_k=2)
    assert len(reranked) >= 1

    rewritten = transform_query("overfitting fixes")
    print("   Transformed query:", rewritten)
    followup = rewrite_with_history(
        "How do you prevent it?",
        [
            {"role": "user", "content": "What is overfitting?"},
            {"role": "assistant", "content": "Overfitting happens when a model memorizes training noise."},
        ],
    )
    print("   Conversation-aware query:", followup)
    ret_eval = evaluate_retrieval("overfitting", q1["retrieved_chunks"])
    ans_eval = evaluate_answer("overfitting", q1["answer"], q1["retrieved_chunks"])
    print("   Eval:", {"retrieval": ret_eval, "answer": ans_eval})

    print("6. Testing document deletion & persistent storage check...")
    del_res = delete_document_everywhere("neural_networks_sample.pdf")
    assert del_res["chunks_removed"] >= 2
    persisted_count = get_collection().count()
    assert persisted_count > 0
    print("   Persisted ChromaDB chunks:", persisted_count, "| Docs:", [d["document_name"] for d in list_indexed_documents()])

    print("7. Testing FastAPI endpoints via TestClient...")
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        kb_resp = client.get("/kb/info")
        assert kb_resp.status_code == 200
        assert kb_resp.json()["total_chunks"] > 0

        chat_resp = client.post(
            "/chat",
            json={
                "question": "Explain supervised vs unsupervised learning.",
                "use_hybrid": True,
                "use_rerank": True,
                "run_eval": True,
            },
        )
        assert chat_resp.status_code == 200
        payload = chat_resp.json()
        assert len(payload["sources"]) >= 1
        print("   FastAPI /chat status 200 | time:", payload["response_time_sec"], "s")

    print("\nALL END-TO-END TESTS PASSED!")


if __name__ == "__main__":
    run_tests()
