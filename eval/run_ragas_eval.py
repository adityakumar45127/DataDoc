"""
Offline RAGAS & Retrieval Ablation Evaluation Pipeline for DataDoc.

Evaluates a single ingested PDF across two retrieval configurations:
  1. "dense": Dense-only baseline (ChromaDB top-5).
  2. "hybrid": Hybrid + Rerank (BM25 + Dense -> RRF k=60 -> CrossEncoder top-10 -> top-5).

Metrics reported:
  - RAGAS (on answerable questions: "exact_lookup" + "multi_page"):
    faithfulness, context_precision, context_recall, answer_relevancy
  - Page Hit@5 Recall (deterministic check on answerable questions)
  - Unanswerable Refusal Accuracy (exact match against REFUSAL_TEXT)
  - Latency stats (p50 and p95 for retrieval_ms, rerank_ms, and total_ms)

Runs completely offline without a Streamlit runtime or OpenAI API key.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

# Ensure project root is importable when invoked as `python eval/run_ragas_eval.py`.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from src.ingestion import get_chroma_collection, get_embedding_model, ingest_pdf
from src.prompts import REFUSAL_TEXT
from src.retriever import get_reranker_model, query_document
from src.utils.env_loader import get_google_api_key, get_groq_api_key, get_secret

logger = logging.getLogger("datadoc.eval")
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
    logger.addHandler(_handler)
logger.setLevel(logging.INFO)

ANSWERABLE_CATEGORIES = {"exact_lookup", "multi_page"}
UNANSWERABLE_CATEGORY = "unanswerable"
REQUIRED_FIELDS = {"id", "category", "question", "ground_truth", "expected_pages"}


def load_eval_set(
    eval_path: str | Path,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Load and validate evaluation Q&A entries from JSON."""
    path = Path(eval_path)
    if not path.exists():
        raise FileNotFoundError(f"Evaluation dataset not found: {path}")

    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)

    if not isinstance(data, list) or not data:
        raise ValueError(f"Evaluation dataset must be a non-empty JSON list: {path}")

    validated: list[dict[str, Any]] = []
    for idx, item in enumerate(data):
        if not isinstance(item, dict):
            raise ValueError(f"Entry at index {idx} must be an object.")
        missing = REQUIRED_FIELDS - set(item.keys())
        if missing:
            raise ValueError(f"Entry {item.get('id', idx)} missing fields: {sorted(missing)}")
        validated.append(
            {
                "id": str(item["id"]),
                "category": str(item["category"]),
                "question": str(item["question"]),
                "ground_truth": str(item["ground_truth"]),
                "expected_pages": [int(p) for p in item["expected_pages"]],
            }
        )

    if limit is not None:
        if limit <= 0:
            raise ValueError("--limit must be a positive integer.")
        validated = validated[:limit]

    return validated


def compute_page_hit_at_5(
    expected_pages: list[int],
    retrieved_pages: list[int],
) -> bool:
    """Return True if at least one expected page appears in the top-5 retrieved pages."""
    if not expected_pages:
        return False
    top5 = set(retrieved_pages[:5])
    return any(page in top5 for page in expected_pages)


def is_exact_refusal(answer: str) -> bool:
    """Return True if the model answer matches the exact strict refusal string."""
    return answer.strip() == REFUSAL_TEXT


def compute_percentile(values: list[float], percentile: float) -> float | None:
    """Compute a percentile (e.g. 50, 95) rounded to 2 decimal places."""
    if not values:
        return None
    return round(float(np.percentile(values, percentile)), 2)


def resolve_judge_provider(requested: str | None = None) -> str:
    """Select 'gemini' or 'groq' based on explicit argument or available keys."""
    if requested:
        choice = requested.lower().strip()
        if choice not in ("gemini", "groq"):
            raise ValueError(f"Unsupported --judge-provider={requested!r}. Use 'gemini' or 'groq'.")
        if choice == "gemini" and not get_google_api_key():
            raise RuntimeError("GOOGLE_API_KEY is not set in environment or .env.")
        if choice == "groq" and not get_groq_api_key():
            raise RuntimeError("GROQ_API_KEY is not set in environment or .env.")
        return choice

    if get_google_api_key():
        return "gemini"
    if get_groq_api_key():
        return "groq"
    raise RuntimeError(
        "No judge LLM credentials found. Set GOOGLE_API_KEY or GROQ_API_KEY in .env."
    )


def build_ragas_judge_and_embeddings(
    judge_provider: str,
    embedding_model: Any,
) -> tuple[Any, Any]:
    """Build LangChain-backed RAGAS LLM judge and HuggingFace embeddings (no OpenAI)."""
    from ragas.embeddings import BaseRagasEmbeddings
    from ragas.llms import LangchainLLMWrapper

    class SentenceTransformerRagasEmbeddings(BaseRagasEmbeddings):
        """Ragas BaseRagasEmbeddings adapter over CPU SentenceTransformer."""

        def __init__(self, st_model: Any) -> None:
            super().__init__()
            self._model = st_model

        def embed_query(self, text: str) -> list[float]:
            vec = self._model.encode(text, show_progress_bar=False, convert_to_numpy=True)
            return vec.tolist()

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            vecs = self._model.encode(
                list(texts), show_progress_bar=False, convert_to_numpy=True
            )
            return vecs.tolist()

        async def aembed_query(self, text: str) -> list[float]:
            return await asyncio.to_thread(self.embed_query, text)

        async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
            return await asyncio.to_thread(self.embed_documents, texts)

    if judge_provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        model_name = get_secret("GEMINI_MODEL", config.DEFAULT_GEMINI_MODEL) or config.DEFAULT_GEMINI_MODEL
        lc_llm = ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=get_google_api_key(),
            temperature=0.0,
            timeout=30,
            max_retries=2,
        )
    else:
        from langchain_groq import ChatGroq

        model_name = get_secret("GROQ_MODEL", config.DEFAULT_GROQ_MODEL) or config.DEFAULT_GROQ_MODEL
        lc_llm = ChatGroq(
            model=model_name,
            groq_api_key=get_groq_api_key(),
            temperature=0.0,
            request_timeout=30.0,
            max_retries=2,
        )

    ragas_llm = LangchainLLMWrapper(lc_llm)
    ragas_embeddings = SentenceTransformerRagasEmbeddings(embedding_model)
    return ragas_llm, ragas_embeddings


def _safe_mean(values: list[Any]) -> float | None:
    clean = [
        float(v)
        for v in values
        if v is not None and not (isinstance(v, float) and math.isnan(v))
    ]
    if not clean:
        return None
    return round(sum(clean) / len(clean), 4)


def run_ragas_metrics(
    answerable_records: list[dict[str, Any]],
    judge_llm: Any,
    ragas_embeddings: Any,
    max_workers: int = 1,
) -> dict[str, float | None]:
    """Compute RAGAS faithfulness, context_precision, context_recall, and answer_relevancy."""
    empty_scores: dict[str, float | None] = {
        "faithfulness": None,
        "context_precision": None,
        "context_recall": None,
        "answer_relevancy": None,
    }
    if not answerable_records:
        return empty_scores

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        from ragas import EvaluationDataset, RunConfig, evaluate
        from ragas.metrics import (
            Faithfulness,
            LLMContextPrecisionWithReference,
            LLMContextRecall,
            ResponseRelevancy,
        )

    samples = [
        {
            "user_input": rec["question"],
            "retrieved_contexts": rec["retrieved_contexts"] or [""],
            "response": rec["answer"],
            "reference": rec["ground_truth"],
        }
        for rec in answerable_records
    ]
    dataset = EvaluationDataset.from_list(samples)
    metrics = [
        Faithfulness(),
        LLMContextPrecisionWithReference(),
        LLMContextRecall(),
        ResponseRelevancy(),
    ]
    run_cfg = RunConfig(
        timeout=90,
        max_retries=5,
        max_wait=30,
        max_workers=max_workers,
    )

    result = evaluate(
        dataset=dataset,
        metrics=metrics,
        llm=judge_llm,
        embeddings=ragas_embeddings,
        run_config=run_cfg,
        raise_exceptions=False,
        show_progress=True,
    )
    df = result.to_pandas()

    def _extract_col(*candidate_names: str) -> float | None:
        for col in candidate_names:
            if col in df.columns:
                return _safe_mean(df[col].tolist())
        return None

    return {
        "faithfulness": _extract_col("faithfulness"),
        "context_precision": _extract_col(
            "context_precision",
            "llm_context_precision_with_reference",
        ),
        "context_recall": _extract_col("context_recall"),
        "answer_relevancy": _extract_col("answer_relevancy"),
    }


def summarize_mode_results(
    records: list[dict[str, Any]],
    ragas_scores: dict[str, float | None] | None = None,
) -> dict[str, Any]:
    """Aggregate deterministic retrieval, refusal, latency, and RAGAS metrics."""
    ragas = ragas_scores or {
        "faithfulness": None,
        "context_precision": None,
        "context_recall": None,
        "answer_relevancy": None,
    }

    answerable = [r for r in records if r["category"] in ANSWERABLE_CATEGORIES]
    unanswerable = [r for r in records if r["category"] == UNANSWERABLE_CATEGORY]

    page_hits = [bool(r.get("page_hit_at_5")) for r in answerable]
    page_hit_at_5 = round(sum(page_hits) / len(page_hits), 4) if page_hits else None

    refusals = [bool(r.get("refusal_correct")) for r in unanswerable]
    refusal_accuracy = round(sum(refusals) / len(refusals), 4) if refusals else None

    retrieval_latencies = [float(r["latencies"]["retrieval_ms"]) for r in records]
    rerank_latencies = [float(r["latencies"]["rerank_ms"]) for r in records]
    total_latencies = [float(r["latencies"]["total_ms"]) for r in records]

    return {
        "total_questions": len(records),
        "answerable_count": len(answerable),
        "unanswerable_count": len(unanswerable),
        "faithfulness": ragas.get("faithfulness"),
        "context_precision": ragas.get("context_precision"),
        "context_recall": ragas.get("context_recall"),
        "answer_relevancy": ragas.get("answer_relevancy"),
        "page_hit_at_5": page_hit_at_5,
        "refusal_accuracy": refusal_accuracy,
        "latency_ms": {
            "retrieval_p50": compute_percentile(retrieval_latencies, 50),
            "retrieval_p95": compute_percentile(retrieval_latencies, 95),
            "rerank_p50": compute_percentile(rerank_latencies, 50),
            "rerank_p95": compute_percentile(rerank_latencies, 95),
            "total_p50": compute_percentile(total_latencies, 50),
            "total_p95": compute_percentile(total_latencies, 95),
        },
    }


def _fmt_pct_or_score(value: float | None) -> str:
    if value is None:
        return "N/A"
    return f"{value:.4f}"


def _fmt_delta(dense_val: float | None, hybrid_val: float | None, unit: str = "") -> str:
    if dense_val is None or hybrid_val is None:
        return "N/A"
    diff = hybrid_val - dense_val
    sign = "+" if diff >= 0 else ""
    if unit == "ms":
        return f"{sign}{diff:.1f} ms"
    return f"{sign}{diff:.4f}"


def _fmt_latency(p50: float | None, p95: float | None) -> str:
    if p50 is None or p95 is None:
        return "N/A"
    return f"{p50:.1f} / {p95:.1f} ms"


def render_benchmark_markdown(
    dense_summary: dict[str, Any],
    hybrid_summary: dict[str, Any],
    metadata: dict[str, Any],
) -> str:
    """Render a clean Dense Baseline vs Hybrid + Rerank comparison table in Markdown."""
    d_lat = dense_summary["latency_ms"]
    h_lat = hybrid_summary["latency_ms"]

    lines = [
        "# DataDoc RAG Benchmark Summary",
        "",
        f"- **Generated (UTC):** {metadata.get('timestamp_utc', 'N/A')}",
        f"- **PDF Evaluated:** `{metadata.get('pdf_file', 'N/A')}` ({metadata.get('page_count', '?')} pages, {metadata.get('chunk_count', '?')} chunks)",
        f"- **Eval Set:** `{metadata.get('eval_set', 'N/A')}` ({dense_summary['total_questions']} questions: {dense_summary['answerable_count']} answerable, {dense_summary['unanswerable_count']} unanswerable)",
        f"- **Judge Provider:** `{metadata.get('judge_provider', 'skipped')}`",
        "",
        "| Metric | Dense Only (Baseline) | Hybrid + Rerank | Delta (Hybrid - Dense) |",
        "|---|---:|---:|---:|",
        f"| Context Recall | {_fmt_pct_or_score(dense_summary['context_recall'])} | {_fmt_pct_or_score(hybrid_summary['context_recall'])} | {_fmt_delta(dense_summary['context_recall'], hybrid_summary['context_recall'])} |",
        f"| Context Precision | {_fmt_pct_or_score(dense_summary['context_precision'])} | {_fmt_pct_or_score(hybrid_summary['context_precision'])} | {_fmt_delta(dense_summary['context_precision'], hybrid_summary['context_precision'])} |",
        f"| Faithfulness | {_fmt_pct_or_score(dense_summary['faithfulness'])} | {_fmt_pct_or_score(hybrid_summary['faithfulness'])} | {_fmt_delta(dense_summary['faithfulness'], hybrid_summary['faithfulness'])} |",
        f"| Answer Relevancy | {_fmt_pct_or_score(dense_summary['answer_relevancy'])} | {_fmt_pct_or_score(hybrid_summary['answer_relevancy'])} | {_fmt_delta(dense_summary['answer_relevancy'], hybrid_summary['answer_relevancy'])} |",
        f"| Page Hit@5 Recall | {_fmt_pct_or_score(dense_summary['page_hit_at_5'])} | {_fmt_pct_or_score(hybrid_summary['page_hit_at_5'])} | {_fmt_delta(dense_summary['page_hit_at_5'], hybrid_summary['page_hit_at_5'])} |",
        f"| Unanswerable Refusal Accuracy | {_fmt_pct_or_score(dense_summary['refusal_accuracy'])} | {_fmt_pct_or_score(hybrid_summary['refusal_accuracy'])} | {_fmt_delta(dense_summary['refusal_accuracy'], hybrid_summary['refusal_accuracy'])} |",
        f"| Retrieval Latency (p50 / p95) | {_fmt_latency(d_lat['retrieval_p50'], d_lat['retrieval_p95'])} | {_fmt_latency(h_lat['retrieval_p50'], h_lat['retrieval_p95'])} | {_fmt_delta(d_lat['retrieval_p50'], h_lat['retrieval_p50'], 'ms')} (p50) |",
        f"| Rerank Latency (p50 / p95) | {_fmt_latency(d_lat['rerank_p50'], d_lat['rerank_p95'])} | {_fmt_latency(h_lat['rerank_p50'], h_lat['rerank_p95'])} | {_fmt_delta(d_lat['rerank_p50'], h_lat['rerank_p50'], 'ms')} (p50) |",
        f"| Total Latency (p50 / p95) | {_fmt_latency(d_lat['total_p50'], d_lat['total_p95'])} | {_fmt_latency(h_lat['total_p50'], h_lat['total_p95'])} | {_fmt_delta(d_lat['total_p50'], h_lat['total_p50'], 'ms')} (p50) |",
        "",
    ]
    return "\n".join(lines)


def _evaluate_single_mode(
    questions: list[dict[str, Any]],
    retrieval_mode: str,
    doc_id: str,
    collection: Any,
    bm25_index: Any,
    embedding_model: Any,
    reranker: Any,
    delay: float,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for idx, item in enumerate(questions):
        logger.info(
            "Evaluating [%s] (%d/%d) id=%s category=%s",
            retrieval_mode,
            idx + 1,
            len(questions),
            item["id"],
            item["category"],
        )
        rag_res = query_document(
            question=item["question"],
            doc_id=doc_id,
            retrieval_mode=retrieval_mode,  # type: ignore[arg-type]
            collection=collection,
            bm25_index=bm25_index,
            embedding_model=embedding_model,
            reranker=reranker,
        )
        retrieved_pages = [src.page_number for src in rag_res.sources]
        retrieved_contexts = [src.text for src in rag_res.sources]

        page_hit = (
            compute_page_hit_at_5(item["expected_pages"], retrieved_pages)
            if item["category"] in ANSWERABLE_CATEGORIES
            else None
        )
        refusal_ok = (
            is_exact_refusal(rag_res.answer)
            if item["category"] == UNANSWERABLE_CATEGORY
            else None
        )

        records.append(
            {
                "id": item["id"],
                "category": item["category"],
                "question": item["question"],
                "ground_truth": item["ground_truth"],
                "expected_pages": item["expected_pages"],
                "retrieval_mode": retrieval_mode,
                "answer": rag_res.answer,
                "provider": rag_res.provider,
                "model": rag_res.model,
                "retrieved_pages": retrieved_pages,
                "retrieved_contexts": retrieved_contexts,
                "page_hit_at_5": page_hit,
                "refusal_correct": refusal_ok,
                "latencies": {
                    "retrieval_ms": rag_res.latencies.retrieval_ms,
                    "rerank_ms": rag_res.latencies.rerank_ms,
                    "llm_ms": rag_res.latencies.llm_ms,
                    "total_ms": rag_res.latencies.total_ms,
                },
            }
        )

        if delay > 0 and idx < len(questions) - 1:
            time.sleep(delay)

    return records


def run_evaluation(
    pdf_path: str | Path,
    eval_set_path: str | Path = "eval/sample_questions.json",
    limit: int | None = None,
    delay: float = 2.0,
    judge_provider: str | None = None,
    output_json: str | Path = "eval/results.json",
    output_md: str | Path = "eval/benchmark_summary.md",
    skip_ragas: bool = False,
) -> dict[str, Any]:
    """Run the full offline Dense vs Hybrid+Rerank evaluation and persist outputs."""
    pdf_file = Path(pdf_path)
    if not pdf_file.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_file}")

    questions = load_eval_set(eval_set_path, limit=limit)
    active_judge_provider = "skipped" if skip_ragas else resolve_judge_provider(judge_provider)

    logger.info("Loading embedding and reranker models on CPU...")
    embedding_model = get_embedding_model()
    reranker = get_reranker_model()
    collection = get_chroma_collection()

    logger.info("Ingesting PDF once: %s", pdf_file)
    ingestion = ingest_pdf(
        pdf_path=pdf_file,
        collection=collection,
        embedding_model=embedding_model,
    )
    logger.info(
        "Ingestion ready | doc_id=%s pages=%d chunks=%d",
        ingestion.doc_id,
        ingestion.page_count,
        ingestion.chunk_count,
    )

    dense_records = _evaluate_single_mode(
        questions=questions,
        retrieval_mode="dense",
        doc_id=ingestion.doc_id,
        collection=collection,
        bm25_index=ingestion.bm25_index,
        embedding_model=embedding_model,
        reranker=None,
        delay=delay,
    )
    hybrid_records = _evaluate_single_mode(
        questions=questions,
        retrieval_mode="hybrid",
        doc_id=ingestion.doc_id,
        collection=collection,
        bm25_index=ingestion.bm25_index,
        embedding_model=embedding_model,
        reranker=reranker,
        delay=delay,
    )

    if skip_ragas:
        dense_ragas = None
        hybrid_ragas = None
    else:
        logger.info("Running RAGAS judge evaluation using provider=%s...", active_judge_provider)
        judge_llm, ragas_embeddings = build_ragas_judge_and_embeddings(
            judge_provider=active_judge_provider,
            embedding_model=embedding_model,
        )
        dense_answerable = [r for r in dense_records if r["category"] in ANSWERABLE_CATEGORIES]
        hybrid_answerable = [r for r in hybrid_records if r["category"] in ANSWERABLE_CATEGORIES]
        dense_ragas = run_ragas_metrics(dense_answerable, judge_llm, ragas_embeddings)
        hybrid_ragas = run_ragas_metrics(hybrid_answerable, judge_llm, ragas_embeddings)

    dense_summary = summarize_mode_results(dense_records, dense_ragas)
    hybrid_summary = summarize_mode_results(hybrid_records, hybrid_ragas)

    metadata = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "pdf_file": str(pdf_file),
        "doc_id": ingestion.doc_id,
        "parser_version": ingestion.parser_version,
        "page_count": ingestion.page_count,
        "chunk_count": ingestion.chunk_count,
        "eval_set": str(eval_set_path),
        "judge_provider": active_judge_provider,
        "delay_seconds": delay,
    }

    payload = {
        "metadata": metadata,
        "summary": {
            "dense": dense_summary,
            "hybrid": hybrid_summary,
        },
        "results": {
            "dense": dense_records,
            "hybrid": hybrid_records,
        },
    }

    json_out_path = Path(output_json)
    json_out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(json_out_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)

    markdown_summary = render_benchmark_markdown(dense_summary, hybrid_summary, metadata)
    md_out_path = Path(output_md)
    md_out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(md_out_path, "w", encoding="utf-8") as fh:
        fh.write(markdown_summary)

    logger.info("Saved full results to %s", json_out_path)
    logger.info("Saved Markdown benchmark summary to %s", md_out_path)
    print("\n" + markdown_summary)
    return payload


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Offline RAGAS + Ablation Evaluation for DataDoc (Dense vs Hybrid+Rerank)."
    )
    parser.add_argument(
        "--pdf",
        required=True,
        help="Path to the PDF document to ingest and evaluate.",
    )
    parser.add_argument(
        "--eval-set",
        default="eval/sample_questions.json",
        help="Path to evaluation Q&A JSON file (default: eval/sample_questions.json).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional max number of questions to evaluate (for quick smoke runs).",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=2.0,
        help="Delay in seconds between LLM calls (default: 2.0).",
    )
    parser.add_argument(
        "--judge-provider",
        choices=["gemini", "groq"],
        default=None,
        help="LLM judge provider for RAGAS metrics (auto-selected from .env if omitted).",
    )
    parser.add_argument(
        "--output-json",
        default="eval/results.json",
        help="Output path for detailed JSON results (default: eval/results.json).",
    )
    parser.add_argument(
        "--output-md",
        default="eval/benchmark_summary.md",
        help="Output path for Markdown comparison table (default: eval/benchmark_summary.md).",
    )
    parser.add_argument(
        "--skip-ragas",
        action="store_true",
        help="Skip LLM-as-judge RAGAS scoring and compute Page Hit@5, Refusal, and Latencies only.",
    )
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    run_evaluation(
        pdf_path=args.pdf,
        eval_set_path=args.eval_set,
        limit=args.limit,
        delay=args.delay,
        judge_provider=args.judge_provider,
        output_json=args.output_json,
        output_md=args.output_md,
        skip_ragas=args.skip_ragas,
    )


if __name__ == "__main__":
    main()
