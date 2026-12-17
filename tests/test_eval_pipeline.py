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
    _format_judge_contexts,
    build_ragas_metrics,
    compute_mrr_at_k,
    compute_page_hit_at_5,
    compute_page_hit_at_k,
    is_exact_refusal,
    load_eval_set,
    parse_args,
    parse_judge_json,
    render_benchmark_markdown,
    resolve_judge_model,
    run_evaluation,
    run_fast_llm_judge,
    run_ragas_metrics,
    run_score_only,
    summarize_mode_results,
)
from src.prompts import REFUSAL_TEXT
from src.retriever import LatencyBreakdown, RAGResponse, RetrievedChunk


def test_sample_questions_json_schema_and_categories():
    items = load_eval_set("eval/sample_questions.json")
    assert len(items) == 35

    categories = [item["category"] for item in items]
    assert set(categories) == {"exact_lookup", "multi_page", "unanswerable"}
    assert categories.count("exact_lookup") == 14
    assert categories.count("multi_page") == 14
    assert categories.count("unanswerable") == 7

    limited = load_eval_set("eval/sample_questions.json", limit=3)
    assert len(limited) == 3

    for item in items:
        assert item["id"]
        assert item["question"]
        assert item["ground_truth"]
        assert isinstance(item["expected_pages"], list)


def test_page_hit_at_k_mrr_and_refusal_calculators():
    assert compute_page_hit_at_k([83], [83, 12, 90, 91, 92], k=1) is True
    assert compute_page_hit_at_k([83], [12, 83, 90, 91, 92], k=1) is False
    assert compute_page_hit_at_k([83], [12, 83, 90, 91, 92], k=3) is True
    assert compute_page_hit_at_5([83], [12, 83, 90, 91, 92]) is True
    assert compute_page_hit_at_5([83], [1, 2, 3, 4, 5, 83]) is False
    assert compute_page_hit_at_5([], [1, 2, 3]) is False

    assert compute_mrr_at_k([83], [83, 10, 20], k=5) == 1.0
    assert compute_mrr_at_k([83], [10, 83, 20], k=5) == 0.5
    assert compute_mrr_at_k([83], [10, 20, 30, 83, 40], k=5) == 0.25
    assert compute_mrr_at_k([83], [10, 20, 30, 40, 50, 83], k=5) == 0.0

    assert is_exact_refusal(REFUSAL_TEXT) is True
    assert is_exact_refusal(f"  {REFUSAL_TEXT}\n") is True
    assert is_exact_refusal("I guess it might be 42.") is False


def test_summarize_and_render_markdown():
    dense_records = [
        {
            "id": "q01",
            "category": "exact_lookup",
            "expected_pages": [83],
            "retrieved_pages": [12, 83, 90, 91, 92],
            "latencies": {"retrieval_ms": 10.0, "rerank_ms": 0.0, "total_ms": 210.0},
            "ragas": {
                "faithfulness": 0.70,
                "context_precision": 0.60,
                "context_recall": 0.50,
                "answer_relevancy": 0.75,
            },
        },
        {
            "id": "q02",
            "category": "multi_page",
            "expected_pages": [14, 15],
            "retrieved_pages": [99, 98, 97, 96, 95],
            "latencies": {"retrieval_ms": 15.0, "rerank_ms": 0.0, "total_ms": 215.0},
            "ragas": {
                "faithfulness": None,
                "context_precision": 0.60,
                "context_recall": 0.50,
                "answer_relevancy": 0.75,
            },
        },
        {
            "id": "q03",
            "category": "unanswerable",
            "expected_pages": [],
            "retrieved_pages": [1, 2, 3, 4, 5],
            "answer": REFUSAL_TEXT,
            "latencies": {"retrieval_ms": 20.0, "rerank_ms": 0.0, "total_ms": 220.0},
        },
    ]
    hybrid_records = [
        {
            "id": "q01",
            "category": "exact_lookup",
            "expected_pages": [83],
            "retrieved_pages": [83, 12, 90, 91, 92],
            "latencies": {"retrieval_ms": 30.0, "rerank_ms": 800.0, "total_ms": 1050.0},
            "ragas": {
                "faithfulness": 0.90,
                "context_precision": 0.85,
                "context_recall": 0.95,
                "answer_relevancy": 0.92,
            },
        },
        {
            "id": "q02",
            "category": "multi_page",
            "expected_pages": [14, 15],
            "retrieved_pages": [1, 2, 15, 4, 5],
            "latencies": {"retrieval_ms": 35.0, "rerank_ms": 825.0, "total_ms": 1075.0},
            "ragas": {
                "faithfulness": 0.90,
                "context_precision": 0.85,
                "context_recall": 0.95,
                "answer_relevancy": 0.92,
            },
        },
        {
            "id": "q03",
            "category": "unanswerable",
            "expected_pages": [],
            "retrieved_pages": [1, 2, 3, 4, 5],
            "answer": REFUSAL_TEXT,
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

    assert dense_summary["page_hit_at_1"] == 0.0
    assert dense_summary["multi_page_page_hit_at_1"] == 0.0
    assert dense_summary["page_hit_at_3"] == 0.5
    assert dense_summary["page_hit_at_5"] == 0.5
    assert dense_summary["mrr_at_5"] == 0.25
    assert dense_summary["exact_lookup_mrr_at_5"] == 0.5
    assert dense_summary["multi_page_mrr_at_5"] == 0.0

    assert hybrid_summary["page_hit_at_1"] == 0.5
    assert hybrid_summary["exact_lookup_page_hit_at_1"] == 1.0
    assert hybrid_summary["multi_page_page_hit_at_1"] == 0.0
    assert hybrid_summary["page_hit_at_3"] == 1.0
    assert hybrid_summary["page_hit_at_5"] == 1.0
    assert hybrid_summary["mrr_at_5"] == round((1.0 + 1 / 3) / 2, 4)
    assert hybrid_summary["exact_lookup_mrr_at_5"] == 1.0
    assert hybrid_summary["multi_page_mrr_at_5"] == round(1 / 3, 4)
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
    assert "| Context Recall | 0.5000 (2/2) | 0.9500 (2/2) | +0.4500 |" in md
    assert "| Faithfulness (LLM Judge) | 0.7000 (1/2) | 0.9000 (2/2) | +0.2000 |" in md
    assert "| Page Hit@1 (Overall) | 0.0000 | 0.5000 | +0.5000 |" in md
    assert "| Page Hit@1 (Exact Lookup) | 0.0000 | 1.0000 | +1.0000 |" in md
    assert "| Page Hit@1 (Multi-Page) | 0.0000 | 0.0000 | +0.0000 |" in md
    assert "| MRR@5 (Overall) | 0.2500 | 0.6667 | +0.4167 |" in md
    assert "| MRR@5 (Multi-Page) | 0.0000 | 0.3333 | +0.3333 |" in md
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
        lambda records, judge, emb, **kwargs: {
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
            metric_delay=0.0,
            mode_delay=0.0,
        )
        assert out_json.exists()
        assert out_md.exists()
        assert payload["summary"]["dense"]["page_hit_at_5"] == 0.0
        assert payload["summary"]["hybrid"]["page_hit_at_5"] == 1.0
        assert payload["summary"]["hybrid"]["refusal_accuracy"] == 1.0
        assert payload["summary"]["hybrid"]["faithfulness"] == 0.88


def test_ragas_answer_relevancy_strictness_and_error_logging(monkeypatch, caplog):
    metrics = dict(build_ragas_metrics())
    assert metrics["answer_relevancy"].strictness == 1

    import logging
    import pandas as pd
    import ragas

    def _mock_evaluate(dataset, metrics, **kwargs):
        metric_name = getattr(metrics[0], "name", "unknown")
        if metric_name == "answer_relevancy":
            raise RuntimeError("Simulated judge failure")
        return SimpleNamespace(
            to_pandas=lambda: pd.DataFrame({metric_name: [0.85]})
        )

    monkeypatch.setattr(ragas, "evaluate", _mock_evaluate)

    records = [
        {
            "question": "What is Mason gain formula?",
            "retrieved_contexts": ["Mason gain formula computes transmittance."],
            "answer": "Mason gain formula computes transmittance [Page 67].",
            "ground_truth": "Overall transmittance.",
        }
    ]
    with caplog.at_level(logging.ERROR, logger="datadoc.eval"):
        scores = run_ragas_metrics(
            records,
            judge_llm=object(),
            ragas_embeddings=object(),
            metric_delay=0.0,
        )

    assert scores["faithfulness"] == 0.85
    assert scores["answer_relevancy"] is None
    assert records[0]["ragas"]["faithfulness"] == 0.85
    assert records[0]["ragas"]["answer_relevancy"] is None
    assert any("answer_relevancy" in rec.message for rec in caplog.records)


def test_score_only_fast_judge_and_no_llm_judge(monkeypatch, capsys):
    parsed = parse_args(["--score-only"])
    assert parsed.score_only is True
    assert parsed.results_path == "eval/results.json"
    assert parsed.delay == 1.5
    assert parsed.no_llm_judge is False

    parsed_no_judge = parse_args(["--score-only", "--no-llm-judge", "--judge-provider", "groq", "--judge-model", "openai/gpt-oss-20b"])
    assert parsed_no_judge.no_llm_judge is True
    assert parsed_no_judge.judge_provider == "groq"
    assert parsed_no_judge.judge_model == "openai/gpt-oss-20b"

    assert resolve_judge_model("groq") == "openai/gpt-oss-120b"
    assert resolve_judge_model("groq", "openai/gpt-oss-20b") == "openai/gpt-oss-20b"

    # Verify JSON parser strips <think> blocks, markdown fences, and clamps values
    j = parse_judge_json(
        '<think>Checking {braces} inside reasoning</think>\n'
        '```json\n{"faithfulness": 1.2, "answer_correctness": 0.9, "reason": "Grounded."}\n```'
    )
    assert j == {"faithfulness": 1.0, "answer_correctness": 0.9, "reason": "Grounded."}

    # Verify context truncation defaults to ~700 chars per retrieved chunk
    long_ctx = "A" * 1200
    formatted_ctx = _format_judge_contexts([long_ctx])
    assert len(formatted_ctx) <= 710
    assert formatted_ctx.endswith("...")

    import eval.run_ragas_eval as eval_mod

    def _forbidden(*args, **kwargs):
        raise AssertionError("Ingestion/generation must not run in --score-only mode")

    monkeypatch.setattr(eval_mod, "ingest_pdf", _forbidden)
    monkeypatch.setattr(eval_mod, "query_document", _forbidden)
    monkeypatch.setattr(eval_mod, "resolve_judge_provider", lambda _: "gemini")

    calls = {"count": 0}

    def _mock_fast_llm(_provider, judge_model=None, timeout=20.0):
        assert timeout == 20.0
        assert judge_model is not None

        def _invoke(_prompt):
            calls["count"] += 1
            return SimpleNamespace(
                content='{"faithfulness": 0.95, "answer_correctness": 0.85, "reason": "Accurate and grounded."}'
            )

        return SimpleNamespace(invoke=_invoke)

    monkeypatch.setattr(eval_mod, "build_fast_judge_llm", _mock_fast_llm)

    saved_fixture = {
        "metadata": {
            "pdf_file": "book.pdf",
            "doc_id": "abc",
            "parser_version": "v2_pymupdf_clean",
            "page_count": 694,
            "chunk_count": 1449,
            "eval_set": "eval/sample_questions.json",
        },
        "summary": {},
        "results": {
            "dense": [
                {
                    "id": "q01",
                    "category": "exact_lookup",
                    "question": "Q1?",
                    "ground_truth": "A1",
                    "expected_pages": [83],
                    "answer": "A1 [Page 83].",
                    "retrieved_pages": [10, 83, 12, 13, 14],
                    "retrieved_contexts": ["ctx"],
                    "latencies": {"retrieval_ms": 50.0, "rerank_ms": 0.0, "total_ms": 500.0},
                },
                {
                    "id": "q02",
                    "category": "multi_page",
                    "question": "Q2?",
                    "ground_truth": "A2",
                    "expected_pages": [14, 15],
                    "answer": "A2 [Page 14].",
                    "retrieved_pages": [14, 10, 12, 13, 16],
                    "retrieved_contexts": ["ctx2"],
                    "latencies": {"retrieval_ms": 55.0, "rerank_ms": 0.0, "total_ms": 520.0},
                },
                {
                    "id": "q03",
                    "category": "unanswerable",
                    "question": "Q3?",
                    "ground_truth": REFUSAL_TEXT,
                    "expected_pages": [],
                    "answer": REFUSAL_TEXT,
                    "retrieved_pages": [1, 2, 3, 4, 5],
                    "retrieved_contexts": ["ctx3"],
                    "latencies": {"retrieval_ms": 40.0, "rerank_ms": 0.0, "total_ms": 400.0},
                },
            ],
            "hybrid": [
                {
                    "id": "q01",
                    "category": "exact_lookup",
                    "question": "Q1?",
                    "ground_truth": "A1",
                    "expected_pages": [83],
                    "answer": "A1 [Page 83].",
                    "retrieved_pages": [83, 10, 12, 13, 14],
                    "retrieved_contexts": ["ctx"],
                    "latencies": {"retrieval_ms": 70.0, "rerank_ms": 700.0, "total_ms": 1200.0},
                },
                {
                    "id": "q02",
                    "category": "multi_page",
                    "question": "Q2?",
                    "ground_truth": "A2",
                    "expected_pages": [14, 15],
                    "answer": "A2 [Page 14][Page 15].",
                    "retrieved_pages": [15, 14, 12, 13, 16],
                    "retrieved_contexts": ["ctx2"],
                    "latencies": {"retrieval_ms": 75.0, "rerank_ms": 720.0, "total_ms": 1250.0},
                },
                {
                    "id": "q03",
                    "category": "unanswerable",
                    "question": "Q3?",
                    "ground_truth": REFUSAL_TEXT,
                    "expected_pages": [],
                    "answer": REFUSAL_TEXT,
                    "retrieved_pages": [1, 2, 3, 4, 5],
                    "retrieved_contexts": ["ctx3"],
                    "latencies": {"retrieval_ms": 60.0, "rerank_ms": 650.0, "total_ms": 1100.0},
                },
            ],
        },
    }

    with tempfile.TemporaryDirectory() as tmpdir:
        res_path = Path(tmpdir) / "results.json"
        md_path = Path(tmpdir) / "benchmark_summary.md"
        res_path.write_text(json.dumps(saved_fixture), encoding="utf-8")

        # 1) Fast LLM judge mode (2 dense + 2 hybrid answerable = 4 calls, skipping unanswerable)
        payload = run_score_only(
            results_path=res_path,
            delay=0.0,
            output_md=md_path,
            no_llm_judge=False,
        )
        assert calls["count"] == 4
        assert payload["summary"]["dense"]["exact_lookup_page_hit_at_1"] == 0.0
        assert payload["summary"]["hybrid"]["exact_lookup_page_hit_at_1"] == 1.0
        assert payload["summary"]["hybrid"]["multi_page_page_hit_at_1"] == 1.0
        assert payload["summary"]["dense"]["mrr_at_5"] == 0.75
        assert payload["summary"]["hybrid"]["mrr_at_5"] == 1.0
        assert payload["results"]["hybrid"][0]["judge"]["answer_correctness"] == 0.85

        reloaded = json.loads(res_path.read_text(encoding="utf-8"))
        assert reloaded["results"]["dense"][0]["judge"]["faithfulness"] == 0.95
        md_text = md_path.read_text(encoding="utf-8")
        assert "0.9500 (2/2)" in md_text
        assert "0.8500 (2/2)" in md_text
        assert "[hybrid 2/2] q02 | faith=0.95 corr=0.85" in capsys.readouterr().out

        # 2) --no-llm-judge deterministic mode (0 additional LLM calls)
        payload_det = run_score_only(
            results_path=res_path,
            delay=0.0,
            output_md=md_path,
            no_llm_judge=True,
        )
        assert calls["count"] == 4
        assert payload_det["metadata"]["judge_provider"] == "skipped"
        assert payload_det["summary"]["hybrid"]["page_hit_at_5"] == 1.0


def test_fast_judge_fail_fast_on_three_consecutive_quota_errors(capsys):
    def _always_429(_prompt):
        raise RuntimeError("429 ResourceExhausted: quota exceeded")

    dense = [
        {"id": f"q{i}", "category": "exact_lookup", "question": "Q?", "ground_truth": "A", "answer": "A", "retrieved_contexts": ["ctx"]}
        for i in range(1, 5)
    ]
    hybrid = [
        {"id": f"q{i}", "category": "exact_lookup", "question": "Q?", "ground_truth": "A", "answer": "A", "retrieved_contexts": ["ctx"]}
        for i in range(1, 5)
    ]

    d_scores, h_scores, exhausted = run_fast_llm_judge(
        dense,
        hybrid,
        judge_llm=SimpleNamespace(invoke=_always_429),
        delay=0.0,
    )
    assert exhausted is True
    assert d_scores["faithfulness"] is None
    assert h_scores["faithfulness"] is None
    # q4 in dense and all of hybrid should not be called after 3 consecutive 429s
    assert "judge" not in dense[3]
    assert "judge" not in hybrid[0]
    out = capsys.readouterr().out
    assert "--judge-provider groq" in out
    assert "--no-llm-judge" in out
