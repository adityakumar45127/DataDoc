"""
Fast offline unit tests for eval/run_ragas_eval.py and eval/sample_questions.json.

Mocks LLM/RAGAS judge calls so tests run quickly without live API keys.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from eval.run_ragas_eval import (
    compute_page_hit_at_5,
    is_exact_refusal,
    load_eval_set,
    render_benchmark_markdown,
    run_evaluation,
    summarize_mode_results,
)
from src.prompts import REFUSAL_TEXT
from src.retriever import LatencyBreakdown, RAGResponse, RetrievedChunk


def test_sample_questions_json_schema_and_categories():
    items = load_eval_set("eval/sample_questions.json")
    assert len(items) == 10

    categories = {item["category"] for item in items}
    assert categories == {"exact_lookup", "multi_page", "unanswerable"}

    limited = load_eval_set("eval/sample_questions.json", limit=3)
    assert len(limited) == 3

    for item in items:
        assert item["id"]
        assert item["question"]
        assert item["ground_truth"]
        assert isinstance(item["expected_pages"], list)


def test_page_hit_at_5_and_refusal_calculators():
    assert compute_page_hit_at_5([83], [12, 83, 90, 91, 92]) is True
    assert compute_page_hit_at_5([83], [1, 2, 3, 4, 5, 83]) is False
    assert compute_page_hit_at_5([], [1, 2, 3]) is False

    assert is_exact_refusal(REFUSAL_TEXT) is True
    assert is_exact_refusal(f"  {REFUSAL_TEXT}\n") is True
    assert is_exact_refusal("I guess it might be 42.") is False


def test_summarize_and_render_markdown():
    dense_records = [
        {
            "id": "q01",
            "category": "exact_lookup",
            "page_hit_at_5": False,
            "refusal_correct": None,
            "latencies": {"retrieval_ms": 10.0, "rerank_ms": 0.0, "total_ms": 210.0},
        },
        {
            "id": "q02",
            "category": "unanswerable",
            "page_hit_at_5": None,
            "refusal_correct": True,
            "latencies": {"retrieval_ms": 20.0, "rerank_ms": 0.0, "total_ms": 220.0},
        },
    ]
    hybrid_records = [
        {
            "id": "q01",
            "category": "exact_lookup",
            "page_hit_at_5": True,
            "refusal_correct": None,
            "latencies": {"retrieval_ms": 30.0, "rerank_ms": 800.0, "total_ms": 1050.0},
        },
        {
            "id": "q02",
            "category": "unanswerable",
            "page_hit_at_5": None,
            "refusal_correct": True,
            "latencies": {"retrieval_ms": 40.0, "rerank_ms": 850.0, "total_ms": 1100.0},
        },
    ]

    dense_ragas = {
        "faithfulness": 0.70,
        "context_precision": 0.60,
        "context_recall": 0.50,
        "answer_relevancy": 0.75,
    }
    hybrid_ragas = {
        "faithfulness": 0.90,
        "context_precision": 0.85,
        "context_recall": 0.95,
        "answer_relevancy": 0.92,
    }

    dense_summary = summarize_mode_results(dense_records, dense_ragas)
    hybrid_summary = summarize_mode_results(hybrid_records, hybrid_ragas)

    assert dense_summary["page_hit_at_5"] == 0.0
    assert hybrid_summary["page_hit_at_5"] == 1.0
    assert dense_summary["refusal_accuracy"] == 1.0
    assert hybrid_summary["latency_ms"]["rerank_p50"] == 825.0

    md = render_benchmark_markdown(
        dense_summary,
        hybrid_summary,
        {
            "timestamp_utc": "2026-12-17 00:00:00 UTC",
            "pdf_file": "sample.pdf",
            "page_count": 10,
            "chunk_count": 25,
            "eval_set": "eval/sample_questions.json",
            "judge_provider": "gemini",
        },
    )
    assert "| Dense Only (Baseline) | Hybrid + Rerank | Delta (Hybrid - Dense) |" in md
    assert "| Context Recall | 0.5000 | 0.9500 | +0.4500 |" in md
    assert "| Page Hit@5 Recall | 0.0000 | 1.0000 | +1.0000 |" in md
    assert "| Unanswerable Refusal Accuracy | 1.0000 | 1.0000 | +0.0000 |" in md


def test_run_evaluation_end_to_end_mocked(monkeypatch):
    sample_pdf = Path("tests/sample.pdf")
    if not sample_pdf.exists():
        pytest.skip("tests/sample.pdf not present")

    import eval.run_ragas_eval as eval_mod

    monkeypatch.setattr(eval_mod, "resolve_judge_provider", lambda _: "gemini")
    monkeypatch.setattr(eval_mod, "get_embedding_model", lambda: object())
    monkeypatch.setattr(eval_mod, "get_reranker_model", lambda: object())
    monkeypatch.setattr(eval_mod, "get_chroma_collection", lambda: object())
    monkeypatch.setattr(
        eval_mod,
        "ingest_pdf",
        lambda **kwargs: SimpleNamespace(
            doc_id="mock_doc",
            parser_version="v2_pymupdf_clean",
            page_count=5,
            chunk_count=12,
            bm25_index=object(),
        ),
    )

    def _mock_query_document(question, retrieval_mode, **kwargs):
        if "stock buyback" in question.lower() or "2030" in question:
            ans = REFUSAL_TEXT
            pages = [1]
        else:
            ans = "Grounded answer [Page 2]."
            pages = [83] if retrieval_mode == "hybrid" else [1]
        return RAGResponse(
            answer=ans,
            sources=[
                RetrievedChunk(
                    chunk_id="c1",
                    doc_id="mock_doc",
                    source_file="sample.pdf",
                    page_number=pages[0],
                    text="Evidence text.",
                )
            ],
            provider="Gemini",
            model="gemini-3.5-flash-lite",
            retrieval_mode=retrieval_mode,
            latencies=LatencyBreakdown(
                retrieval_ms=15.0,
                rerank_ms=500.0 if retrieval_mode == "hybrid" else 0.0,
                llm_ms=300.0,
                total_ms=815.0 if retrieval_mode == "hybrid" else 315.0,
            ),
        )

    monkeypatch.setattr(eval_mod, "query_document", _mock_query_document)
    monkeypatch.setattr(
        eval_mod,
        "build_ragas_judge_and_embeddings",
        lambda **kwargs: (object(), object()),
    )
    monkeypatch.setattr(
        eval_mod,
        "run_ragas_metrics",
        lambda records, judge, emb: {
            "faithfulness": 0.88,
            "context_precision": 0.84,
            "context_recall": 0.90,
            "answer_relevancy": 0.86,
        },
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        eval_file = Path(tmpdir) / "q.json"
        eval_file.write_text(
            json.dumps(
                [
                    {
                        "id": "q1",
                        "category": "exact_lookup",
                        "question": "What is in Example 4.4.3?",
                        "ground_truth": "42",
                        "expected_pages": [83],
                    },
                    {
                        "id": "q2",
                        "category": "unanswerable",
                        "question": "What is Q4 2030 buyback?",
                        "ground_truth": REFUSAL_TEXT,
                        "expected_pages": [],
                    },
                ]
            ),
            encoding="utf-8",
        )
        out_json = Path(tmpdir) / "results.json"
        out_md = Path(tmpdir) / "summary.md"

        payload = run_evaluation(
            pdf_path=sample_pdf,
            eval_set_path=eval_file,
            delay=0.0,
            output_json=out_json,
            output_md=out_md,
        )
        assert out_json.exists()
        assert out_md.exists()
        assert payload["summary"]["dense"]["page_hit_at_5"] == 0.0
        assert payload["summary"]["hybrid"]["page_hit_at_5"] == 1.0
        assert payload["summary"]["hybrid"]["refusal_accuracy"] == 1.0
        assert payload["summary"]["hybrid"]["faithfulness"] == 0.88
