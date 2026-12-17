"""
Offline RAG Evaluation & Ablation Pipeline for DataDoc.

Evaluates a single ingested PDF across two retrieval configurations:
  1. "dense": Dense-only baseline (ChromaDB top-5).
  2. "hybrid": Hybrid + Rerank (BM25 + Dense -> RRF k=60 -> CrossEncoder top-10 -> top-5).

Supports `--score-only` to re-score already-saved answers in `eval/results.json`
using a fast single-call-per-question structured LLM judge (56 calls total for
28 dense + 28 hybrid answerable questions) with fail-fast quota protection and
atomic JSON/Markdown writes.

Also supports `--no-llm-judge` to compute deterministic retrieval, MRR@5,
refusal accuracy, and latency metrics in <1 second with zero API calls.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import os
import re
import sys
import tempfile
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
EXACT_LOOKUP_CATEGORY = "exact_lookup"
MULTI_PAGE_CATEGORY = "multi_page"
UNANSWERABLE_CATEGORY = "unanswerable"
REQUIRED_FIELDS = {"id", "category", "question", "ground_truth", "expected_pages"}

LLM_METRIC_KEYS = (
    "faithfulness",
    "answer_correctness",
    "context_precision",
    "context_recall",
    "answer_relevancy",
)
RAGAS_METRIC_KEYS = (
    "faithfulness",
    "context_precision",
    "context_recall",
    "answer_relevancy",
)

DEFAULT_DELAY_SECONDS = 1.5
DEFAULT_METRIC_DELAY_SECONDS = 5.0
DEFAULT_MODE_DELAY_SECONDS = 15.0
MAX_CONSECUTIVE_QUOTA_ERRORS = 3

JUDGE_PROMPT_TEMPLATE = """You are a strict RAG evaluation judge. Score the candidate Answer from 0.0 to 1.0:
1. faithfulness: Fraction of factual claims in Answer supported by Retrieved Contexts (1.0 if fully grounded or if Answer is "Not found in the uploaded document." when contexts lack the answer; 0.0 if fabricated).
2. answer_correctness: Semantic and factual match of Answer against Ground Truth (1.0 = accurate and complete; 0.0 = wrong or missing).

Question: {question}
Ground Truth: {ground_truth}
Answer: {answer}
Retrieved Contexts:
{contexts}

Reply ONLY with valid JSON (no markdown fences):
{{"faithfulness": 0.0, "answer_correctness": 0.0, "reason": "One short sentence."}}"""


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


def compute_page_hit_at_k(
    expected_pages: list[int],
    retrieved_pages: list[int],
    k: int,
) -> bool:
    """Return True if at least one expected page appears in the top-k retrieved pages."""
    if not expected_pages or k <= 0:
        return False
    top_k = set(retrieved_pages[:k])
    return any(page in top_k for page in expected_pages)


def compute_page_hit_at_5(
    expected_pages: list[int],
    retrieved_pages: list[int],
) -> bool:
    """Return True if at least one expected page appears in the top-5 retrieved pages."""
    return compute_page_hit_at_k(expected_pages, retrieved_pages, k=5)


def compute_mrr_at_k(
    expected_pages: list[int],
    retrieved_pages: list[int],
    k: int = 5,
) -> float:
    """Compute Mean Reciprocal Rank contribution (1/rank of first hit within top-k)."""
    if not expected_pages or k <= 0:
        return 0.0
    expected_set = set(expected_pages)
    for rank, page in enumerate(retrieved_pages[:k], start=1):
        if page in expected_set:
            return round(1.0 / rank, 6)
    return 0.0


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


def resolve_judge_model(judge_provider: str, requested_model: str | None = None) -> str:
    """Resolve the judge model ID, defaulting to config.DEFAULT_GROQ_MODEL for Groq."""
    if requested_model and requested_model.strip():
        return requested_model.strip()
    if judge_provider == "gemini":
        return get_secret("GEMINI_MODEL", config.DEFAULT_GEMINI_MODEL) or config.DEFAULT_GEMINI_MODEL
    return get_secret("GROQ_MODEL", config.DEFAULT_GROQ_MODEL) or config.DEFAULT_GROQ_MODEL


def build_fast_judge_llm(
    judge_provider: str,
    judge_model: str | None = None,
    timeout: float = 20.0,
) -> Any:
    """Create a fast LangChain chat client with strict 20s timeout and max_retries=1."""
    model_name = resolve_judge_model(judge_provider, judge_model)
    if judge_provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=get_google_api_key(),
            temperature=0.0,
            timeout=int(timeout),
            max_retries=1,
        )

    from langchain_groq import ChatGroq

    return ChatGroq(
        model=model_name,
        groq_api_key=get_groq_api_key(),
        temperature=0.0,
        request_timeout=float(timeout),
        max_retries=1,
    )


def _extract_llm_text(response: Any) -> str:
    if response is None:
        return ""
    content = response if isinstance(response, str) else getattr(response, "content", response)
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts).strip()
    return str(content).strip()


def _clamp_unit_float(value: Any) -> float:
    num = float(value)
    if math.isnan(num) or math.isinf(num):
        raise ValueError(f"Non-finite judge score: {value}")
    return round(max(0.0, min(1.0, num)), 4)


def parse_judge_json(raw_text: str) -> dict[str, Any]:
    """Parse strict JSON judge payload, stripping <think> blocks and markdown fences."""
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.IGNORECASE | re.DOTALL).strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned).strip()

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not match:
            raise ValueError(f"Judge output did not contain JSON: {raw_text[:160]}")
        parsed = json.loads(match.group(0))

    if not isinstance(parsed, dict):
        raise ValueError("Judge JSON output must be an object.")

    return {
        "faithfulness": _clamp_unit_float(parsed["faithfulness"]),
        "answer_correctness": _clamp_unit_float(parsed["answer_correctness"]),
        "reason": str(parsed.get("reason", "")).strip(),
    }


def _is_quota_or_rate_limit_error(exc: Exception) -> bool:
    msg = f"{type(exc).__name__}: {exc}".lower()
    return any(
        tok in msg
        for tok in (
            "429",
            "rate limit",
            "rate_limit",
            "quota",
            "resourceexhausted",
            "too many requests",
        )
    )


def _format_judge_contexts(contexts: list[str], max_chars_per_ctx: int = 700) -> str:
    formatted: list[str] = []
    for idx, ctx in enumerate(contexts[:5], start=1):
        snippet = " ".join(str(ctx).split())
        if len(snippet) > max_chars_per_ctx:
            snippet = snippet[: max_chars_per_ctx - 3] + "..."
        formatted.append(f"[{idx}] {snippet}")
    return "\n".join(formatted) if formatted else "[none]"


def run_fast_llm_judge(
    dense_records: list[dict[str, Any]],
    hybrid_records: list[dict[str, Any]],
    judge_llm: Any,
    delay: float = DEFAULT_DELAY_SECONDS,
    max_consecutive_quota_errors: int = MAX_CONSECUTIVE_QUOTA_ERRORS,
) -> tuple[dict[str, float | None], dict[str, float | None], bool]:
    """
    Score answerable records across dense and hybrid modes with 1 LLM call per item.

    Fails fast if `max_consecutive_quota_errors` consecutive 429/quota errors occur.
    Returns (dense_scores, hybrid_scores, quota_exhausted).
    """
    mode_pairs: list[tuple[str, list[dict[str, Any]]]] = [
        ("dense", [r for r in dense_records if r.get("category") in ANSWERABLE_CATEGORIES]),
        ("hybrid", [r for r in hybrid_records if r.get("category") in ANSWERABLE_CATEGORIES]),
    ]

    consecutive_quota = 0
    quota_exhausted = False

    for mode_name, answerable in mode_pairs:
        if quota_exhausted:
            break
        total = len(answerable)
        for idx, rec in enumerate(answerable, start=1):
            prompt = JUDGE_PROMPT_TEMPLATE.format(
                question=rec["question"],
                ground_truth=rec["ground_truth"],
                answer=rec.get("answer", ""),
                contexts=_format_judge_contexts(rec.get("retrieved_contexts") or []),
            )
            t0 = time.perf_counter()
            try:
                raw_resp = judge_llm.invoke(prompt)
                parsed = parse_judge_json(_extract_llm_text(raw_resp))
                elapsed = time.perf_counter() - t0
                consecutive_quota = 0
                rec["judge"] = parsed
                print(
                    f"[{mode_name} {idx}/{total}] {rec['id']} | "
                    f"faith={parsed['faithfulness']:.2f} "
                    f"corr={parsed['answer_correctness']:.2f} ({elapsed:.1f}s)",
                    flush=True,
                )
            except Exception as exc:
                elapsed = time.perf_counter() - t0
                rec["judge"] = {
                    "faithfulness": None,
                    "answer_correctness": None,
                    "reason": f"Judge error: {type(exc).__name__}",
                }
                if _is_quota_or_rate_limit_error(exc):
                    consecutive_quota += 1
                    print(
                        f"[{mode_name} {idx}/{total}] {rec['id']} | "
                        f"QUOTA/429 ({consecutive_quota}/{max_consecutive_quota_errors}) ({elapsed:.1f}s)",
                        flush=True,
                    )
                    if consecutive_quota >= max_consecutive_quota_errors:
                        quota_exhausted = True
                        print(
                            "\nStopping LLM judge early after "
                            f"{max_consecutive_quota_errors} consecutive 429/quota errors. "
                            "Saving partial scores. Try `--judge-provider groq` or `--no-llm-judge`.",
                            flush=True,
                        )
                        break
                else:
                    consecutive_quota = 0
                    print(
                        f"[{mode_name} {idx}/{total}] {rec['id']} | "
                        f"ERROR: {type(exc).__name__}: {exc} ({elapsed:.1f}s)",
                        flush=True,
                    )

            if delay > 0 and not (mode_name == "hybrid" and idx == total):
                time.sleep(delay)

    def _aggregate_judge(rows: list[dict[str, Any]]) -> dict[str, float | None]:
        ans = [r for r in rows if r.get("category") in ANSWERABLE_CATEGORIES]
        return {
            "faithfulness": _safe_mean([(r.get("judge") or {}).get("faithfulness") for r in ans]),
            "answer_correctness": _safe_mean(
                [(r.get("judge") or {}).get("answer_correctness") for r in ans]
            ),
        }

    return _aggregate_judge(dense_records), _aggregate_judge(hybrid_records), quota_exhausted


def build_ragas_judge_and_embeddings(
    judge_provider: str,
    embedding_model: Any,
    judge_model: str | None = None,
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

    model_name = resolve_judge_model(judge_provider, judge_model)
    if judge_provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        lc_llm = ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=get_google_api_key(),
            temperature=0.0,
            timeout=60,
            max_retries=3,
        )
    else:
        from langchain_groq import ChatGroq

        lc_llm = ChatGroq(
            model=model_name,
            groq_api_key=get_groq_api_key(),
            temperature=0.0,
            request_timeout=60.0,
            max_retries=3,
        )

    ragas_llm = LangchainLLMWrapper(lc_llm)
    ragas_embeddings = SentenceTransformerRagasEmbeddings(embedding_model)
    return ragas_llm, ragas_embeddings


def _clean_float_or_none(value: Any) -> float | None:
    if value is None:
        return None
    val = float(value)
    if math.isnan(val):
        return None
    return round(val, 4)


def _safe_mean(values: list[Any]) -> float | None:
    clean = [
        float(v)
        for v in values
        if v is not None and not (isinstance(v, float) and math.isnan(v))
    ]
    if not clean:
        return None
    return round(sum(clean) / len(clean), 4)


class _RagasErrorCollector(logging.Handler):
    """Captures ragas internal job errors so per-metric failures are surfaced clearly."""

    def __init__(self) -> None:
        super().__init__(level=logging.ERROR)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


def build_ragas_metrics() -> list[tuple[str, Any]]:
    """Instantiate RAGAS metrics configured for single-candidate judges (strictness=1)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        from ragas.metrics import (
            Faithfulness,
            LLMContextPrecisionWithReference,
            LLMContextRecall,
            ResponseRelevancy,
        )

    return [
        ("faithfulness", Faithfulness()),
        ("context_precision", LLMContextPrecisionWithReference()),
        ("context_recall", LLMContextRecall()),
        # strictness=1 avoids multi-candidate generation (n>1), which Gemini/Groq reject.
        ("answer_relevancy", ResponseRelevancy(strictness=1)),
    ]


def run_ragas_metrics(
    answerable_records: list[dict[str, Any]],
    judge_llm: Any,
    ragas_embeddings: Any,
    max_workers: int = 1,
    metric_delay: float = DEFAULT_METRIC_DELAY_SECONDS,
) -> dict[str, float | None]:
    """Compute RAGAS metrics one at a time and save per-question scores onto records."""
    scores: dict[str, float | None] = {k: None for k in RAGAS_METRIC_KEYS}
    if not answerable_records:
        return scores

    for rec in answerable_records:
        if not isinstance(rec.get("ragas"), dict):
            rec["ragas"] = {}

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        from ragas import EvaluationDataset, RunConfig, evaluate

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
    run_cfg = RunConfig(
        timeout=180,
        max_retries=5,
        max_wait=60,
        max_workers=max_workers,
    )

    ragas_logger = logging.getLogger("ragas")
    metric_list = build_ragas_metrics()

    for m_idx, (metric_key, metric_obj) in enumerate(metric_list):
        collector = _RagasErrorCollector()
        ragas_logger.addHandler(collector)
        try:
            logger.info("Scoring RAGAS metric '%s' on %d samples...", metric_key, len(samples))
            result = evaluate(
                dataset=dataset,
                metrics=[metric_obj],
                llm=judge_llm,
                embeddings=ragas_embeddings,
                run_config=run_cfg,
                raise_exceptions=False,
                show_progress=True,
            )
            df = result.to_pandas()
            col_candidates = (
                (metric_key, "llm_context_precision_with_reference")
                if metric_key == "context_precision"
                else (metric_key,)
            )
            raw_values: list[Any] = []
            for col in col_candidates:
                if col in df.columns:
                    raw_values = df[col].tolist()
                    break

            for rec, raw_val in zip(answerable_records, raw_values):
                rec["ragas"][metric_key] = _clean_float_or_none(raw_val)

            metric_mean = _safe_mean(raw_values)
            scores[metric_key] = metric_mean

            nan_count = sum(
                1
                for v in raw_values
                if v is None or (isinstance(v, float) and math.isnan(v))
            )
            if not raw_values:
                nan_count = len(answerable_records)
            if metric_mean is None or nan_count > 0 or collector.messages:
                logger.warning(
                    "RAGAS metric '%s' had %d/%d NaN values | mean=%s | captured_errors=%s",
                    metric_key,
                    nan_count,
                    len(answerable_records),
                    metric_mean,
                    collector.messages[:3] if collector.messages else ["none"],
                )
        except Exception as exc:
            logger.exception(
                "RAGAS metric '%s' failed with exception: %s",
                metric_key,
                exc,
            )
            for rec in answerable_records:
                rec["ragas"][metric_key] = None
            scores[metric_key] = None
        finally:
            ragas_logger.removeHandler(collector)

        if metric_delay > 0 and m_idx < len(metric_list) - 1:
            time.sleep(metric_delay)

    return scores


def _recompute_deterministic_row_metrics(records: list[dict[str, Any]]) -> None:
    """Ensure deterministic ranking and refusal fields are populated on every row."""
    for rec in records:
        category = rec.get("category")
        expected_pages = [int(p) for p in (rec.get("expected_pages") or [])]
        retrieved_pages = [int(p) for p in (rec.get("retrieved_pages") or [])]

        if category in ANSWERABLE_CATEGORIES:
            rec["page_hit_at_1"] = compute_page_hit_at_k(expected_pages, retrieved_pages, k=1)
            rec["page_hit_at_3"] = compute_page_hit_at_k(expected_pages, retrieved_pages, k=3)
            rec["page_hit_at_5"] = compute_page_hit_at_k(expected_pages, retrieved_pages, k=5)
            rec["mrr_at_5"] = compute_mrr_at_k(expected_pages, retrieved_pages, k=5)
            rec["refusal_correct"] = None
        elif category == UNANSWERABLE_CATEGORY:
            rec["page_hit_at_1"] = None
            rec["page_hit_at_3"] = None
            rec["page_hit_at_5"] = None
            rec["mrr_at_5"] = None
            rec["refusal_correct"] = is_exact_refusal(str(rec.get("answer", "")))


def summarize_mode_results(
    records: list[dict[str, Any]],
    llm_scores: dict[str, float | None] | None = None,
) -> dict[str, Any]:
    """Aggregate deterministic ranking, refusal, latency, and LLM-judged metrics."""
    _recompute_deterministic_row_metrics(records)
    scores = llm_scores or {}

    answerable = [r for r in records if r["category"] in ANSWERABLE_CATEGORIES]
    exact_lookup = [r for r in records if r["category"] == EXACT_LOOKUP_CATEGORY]
    multi_page = [r for r in records if r["category"] == MULTI_PAGE_CATEGORY]
    unanswerable = [r for r in records if r["category"] == UNANSWERABLE_CATEGORY]

    def _mean_bool(rows: list[dict[str, Any]], key: str) -> float | None:
        if not rows:
            return None
        return round(sum(bool(r.get(key)) for r in rows) / len(rows), 4)

    def _mean_float(rows: list[dict[str, Any]], key: str) -> float | None:
        if not rows:
            return None
        return round(sum(float(r.get(key) or 0.0) for r in rows) / len(rows), 4)

    metric_counts: dict[str, dict[str, int]] = {}
    total_ans = len(answerable)
    for key in LLM_METRIC_KEYS:
        per_row_vals = []
        for r in answerable:
            if isinstance(r.get("judge"), dict) and key in r["judge"]:
                per_row_vals.append(r["judge"][key])
            elif isinstance(r.get("ragas"), dict) and key in r["ragas"]:
                per_row_vals.append(r["ragas"][key])

        if per_row_vals:
            valid = sum(1 for v in per_row_vals if v is not None)
        elif scores.get(key) is not None and total_ans > 0:
            valid = total_ans
        else:
            valid = 0
        metric_counts[key] = {"valid": valid, "total": total_ans}

    retrieval_latencies = [float(r["latencies"]["retrieval_ms"]) for r in records]
    rerank_latencies = [float(r["latencies"]["rerank_ms"]) for r in records]
    total_latencies = [float(r["latencies"]["total_ms"]) for r in records]

    return {
        "total_questions": len(records),
        "answerable_count": len(answerable),
        "exact_lookup_count": len(exact_lookup),
        "multi_page_count": len(multi_page),
        "unanswerable_count": len(unanswerable),
        "faithfulness": scores.get("faithfulness"),
        "answer_correctness": scores.get("answer_correctness"),
        "context_precision": scores.get("context_precision"),
        "context_recall": scores.get("context_recall"),
        "answer_relevancy": scores.get("answer_relevancy"),
        "ragas_counts": metric_counts,
        "page_hit_at_1": _mean_bool(answerable, "page_hit_at_1"),
        "exact_lookup_page_hit_at_1": _mean_bool(exact_lookup, "page_hit_at_1"),
        "multi_page_page_hit_at_1": _mean_bool(multi_page, "page_hit_at_1"),
        "page_hit_at_3": _mean_bool(answerable, "page_hit_at_3"),
        "page_hit_at_5": _mean_bool(answerable, "page_hit_at_5"),
        "mrr_at_5": _mean_float(answerable, "mrr_at_5"),
        "exact_lookup_mrr_at_5": _mean_float(exact_lookup, "mrr_at_5"),
        "multi_page_mrr_at_5": _mean_float(multi_page, "mrr_at_5"),
        "refusal_accuracy": _mean_bool(unanswerable, "refusal_correct"),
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


def _fmt_llm_with_count(summary: dict[str, Any], key: str) -> str:
    val = summary.get(key)
    counts = (summary.get("ragas_counts") or {}).get(key)
    if counts and counts.get("total", 0) > 0:
        suffix = f" ({counts['valid']}/{counts['total']})"
    else:
        suffix = ""
    if val is None:
        return f"N/A{suffix}"
    return f"{val:.4f}{suffix}"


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
        f"| Faithfulness (LLM Judge) | {_fmt_llm_with_count(dense_summary, 'faithfulness')} | {_fmt_llm_with_count(hybrid_summary, 'faithfulness')} | {_fmt_delta(dense_summary.get('faithfulness'), hybrid_summary.get('faithfulness'))} |",
        f"| Answer Correctness (LLM Judge) | {_fmt_llm_with_count(dense_summary, 'answer_correctness')} | {_fmt_llm_with_count(hybrid_summary, 'answer_correctness')} | {_fmt_delta(dense_summary.get('answer_correctness'), hybrid_summary.get('answer_correctness'))} |",
    ]

    # Include optional RAGAS retrieval/relevancy metrics when scored (or when non-zero valid)
    for label, key in (
        ("Context Recall", "context_recall"),
        ("Context Precision", "context_precision"),
        ("Answer Relevancy", "answer_relevancy"),
    ):
        d_has = dense_summary.get(key) is not None
        h_has = hybrid_summary.get(key) is not None
        if d_has or h_has:
            lines.append(
                f"| {label} | {_fmt_llm_with_count(dense_summary, key)} | {_fmt_llm_with_count(hybrid_summary, key)} | {_fmt_delta(dense_summary.get(key), hybrid_summary.get(key))} |"
            )

    lines.extend(
        [
            f"| Page Hit@1 (Overall) | {_fmt_pct_or_score(dense_summary['page_hit_at_1'])} | {_fmt_pct_or_score(hybrid_summary['page_hit_at_1'])} | {_fmt_delta(dense_summary['page_hit_at_1'], hybrid_summary['page_hit_at_1'])} |",
            f"| Page Hit@1 (Exact Lookup) | {_fmt_pct_or_score(dense_summary['exact_lookup_page_hit_at_1'])} | {_fmt_pct_or_score(hybrid_summary['exact_lookup_page_hit_at_1'])} | {_fmt_delta(dense_summary['exact_lookup_page_hit_at_1'], hybrid_summary['exact_lookup_page_hit_at_1'])} |",
            f"| Page Hit@1 (Multi-Page) | {_fmt_pct_or_score(dense_summary['multi_page_page_hit_at_1'])} | {_fmt_pct_or_score(hybrid_summary['multi_page_page_hit_at_1'])} | {_fmt_delta(dense_summary['multi_page_page_hit_at_1'], hybrid_summary['multi_page_page_hit_at_1'])} |",
            f"| Page Hit@3 (Overall) | {_fmt_pct_or_score(dense_summary['page_hit_at_3'])} | {_fmt_pct_or_score(hybrid_summary['page_hit_at_3'])} | {_fmt_delta(dense_summary['page_hit_at_3'], hybrid_summary['page_hit_at_3'])} |",
            f"| Page Hit@5 (Overall) | {_fmt_pct_or_score(dense_summary['page_hit_at_5'])} | {_fmt_pct_or_score(hybrid_summary['page_hit_at_5'])} | {_fmt_delta(dense_summary['page_hit_at_5'], hybrid_summary['page_hit_at_5'])} |",
            f"| MRR@5 (Overall) | {_fmt_pct_or_score(dense_summary['mrr_at_5'])} | {_fmt_pct_or_score(hybrid_summary['mrr_at_5'])} | {_fmt_delta(dense_summary['mrr_at_5'], hybrid_summary['mrr_at_5'])} |",
            f"| MRR@5 (Exact Lookup) | {_fmt_pct_or_score(dense_summary['exact_lookup_mrr_at_5'])} | {_fmt_pct_or_score(hybrid_summary['exact_lookup_mrr_at_5'])} | {_fmt_delta(dense_summary['exact_lookup_mrr_at_5'], hybrid_summary['exact_lookup_mrr_at_5'])} |",
            f"| MRR@5 (Multi-Page) | {_fmt_pct_or_score(dense_summary['multi_page_mrr_at_5'])} | {_fmt_pct_or_score(hybrid_summary['multi_page_mrr_at_5'])} | {_fmt_delta(dense_summary['multi_page_mrr_at_5'], hybrid_summary['multi_page_mrr_at_5'])} |",
            f"| Unanswerable Refusal Accuracy | {_fmt_pct_or_score(dense_summary['refusal_accuracy'])} | {_fmt_pct_or_score(hybrid_summary['refusal_accuracy'])} | {_fmt_delta(dense_summary['refusal_accuracy'], hybrid_summary['refusal_accuracy'])} |",
            f"| Retrieval Latency (p50 / p95) | {_fmt_latency(d_lat['retrieval_p50'], d_lat['retrieval_p95'])} | {_fmt_latency(h_lat['retrieval_p50'], h_lat['retrieval_p95'])} | {_fmt_delta(d_lat['retrieval_p50'], h_lat['retrieval_p50'], 'ms')} (p50) |",
            f"| Rerank Latency (p50 / p95) | {_fmt_latency(d_lat['rerank_p50'], d_lat['rerank_p95'])} | {_fmt_latency(h_lat['rerank_p50'], h_lat['rerank_p95'])} | {_fmt_delta(d_lat['rerank_p50'], h_lat['rerank_p50'], 'ms')} (p50) |",
            f"| Total Latency (p50 / p95) | {_fmt_latency(d_lat['total_p50'], d_lat['total_p95'])} | {_fmt_latency(h_lat['total_p50'], h_lat['total_p95'])} | {_fmt_delta(d_lat['total_p50'], h_lat['total_p50'], 'ms')} (p50) |",
            "",
        ]
    )
    return "\n".join(lines)


def _atomic_write_text(target_path: Path, text: str) -> None:
    """Safely write text via a temporary file + atomic os.replace."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(target_path.parent),
        prefix=f".{target_path.stem}_",
        suffix=".tmp",
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp_name, target_path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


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

        record: dict[str, Any] = {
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
            "latencies": {
                "retrieval_ms": rag_res.latencies.retrieval_ms,
                "rerank_ms": rag_res.latencies.rerank_ms,
                "llm_ms": rag_res.latencies.llm_ms,
                "total_ms": rag_res.latencies.total_ms,
            },
        }
        records.append(record)

        if delay > 0 and idx < len(questions) - 1:
            time.sleep(delay)

    _recompute_deterministic_row_metrics(records)
    return records


def _persist_outputs(
    dense_records: list[dict[str, Any]],
    hybrid_records: list[dict[str, Any]],
    dense_scores: dict[str, float | None] | None,
    hybrid_scores: dict[str, float | None] | None,
    metadata: dict[str, Any],
    active_judge_provider: str,
    output_json: str | Path,
    output_md: str | Path,
) -> dict[str, Any]:
    """Summarize and atomically persist JSON results and Markdown benchmark table."""
    dense_summary = summarize_mode_results(dense_records, dense_scores)
    hybrid_summary = summarize_mode_results(hybrid_records, hybrid_scores)

    updated_metadata = dict(metadata)
    updated_metadata["timestamp_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    updated_metadata["judge_provider"] = active_judge_provider

    payload = {
        "metadata": updated_metadata,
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
    _atomic_write_text(json_out_path, json.dumps(payload, indent=2, ensure_ascii=False))

    markdown_summary = render_benchmark_markdown(dense_summary, hybrid_summary, updated_metadata)
    md_out_path = Path(output_md)
    _atomic_write_text(md_out_path, markdown_summary)

    logger.info("Saved full results to %s", json_out_path)
    logger.info("Saved Markdown benchmark summary to %s", md_out_path)
    print("\n" + markdown_summary)
    return payload


def run_score_only(
    results_path: str | Path = "eval/results.json",
    judge_provider: str | None = None,
    judge_model: str | None = None,
    delay: float = DEFAULT_DELAY_SECONDS,
    output_json: str | Path | None = None,
    output_md: str | Path = "eval/benchmark_summary.md",
    no_llm_judge: bool = False,
) -> dict[str, Any]:
    """
    Re-score saved responses in results.json without PDF ingestion or generation.

    Uses the fast single-call-per-question structured LLM judge (56 calls total
    for 28 dense + 28 hybrid answerable questions), or runs deterministically in
    <1s when `no_llm_judge=True`.
    """
    src_path = Path(results_path)
    if not src_path.exists():
        raise FileNotFoundError(f"Saved results file not found: {src_path}")

    with open(src_path, encoding="utf-8") as fh:
        saved = json.load(fh)

    results = saved.get("results") or {}
    dense_records = list(results.get("dense") or [])
    hybrid_records = list(results.get("hybrid") or [])
    if not dense_records or not hybrid_records:
        raise ValueError(f"Saved results at {src_path} must contain both 'dense' and 'hybrid' results.")

    metadata = dict(saved.get("metadata") or {})
    target_json = output_json or src_path

    if no_llm_judge:
        active_judge_provider = "skipped"
        metadata.pop("judge_model", None)
        dense_scores = None
        hybrid_scores = None
    else:
        active_judge_provider = resolve_judge_provider(judge_provider)
        resolved_model = resolve_judge_model(active_judge_provider, judge_model)
        metadata["judge_model"] = resolved_model
        judge_llm = build_fast_judge_llm(
            active_judge_provider,
            judge_model=resolved_model,
            timeout=20.0,
        )
        logger.info(
            "Running fast single-call LLM judge (%s / %s) with delay=%.1fs...",
            active_judge_provider,
            resolved_model,
            delay,
        )
        dense_scores, hybrid_scores, _ = run_fast_llm_judge(
            dense_records=dense_records,
            hybrid_records=hybrid_records,
            judge_llm=judge_llm,
            delay=delay,
        )

    return _persist_outputs(
        dense_records=dense_records,
        hybrid_records=hybrid_records,
        dense_scores=dense_scores,
        hybrid_scores=hybrid_scores,
        metadata=metadata,
        active_judge_provider=active_judge_provider,
        output_json=target_json,
        output_md=output_md,
    )


def run_evaluation(
    pdf_path: str | Path,
    eval_set_path: str | Path = "eval/sample_questions.json",
    limit: int | None = None,
    delay: float = DEFAULT_DELAY_SECONDS,
    judge_provider: str | None = None,
    judge_model: str | None = None,
    output_json: str | Path = "eval/results.json",
    output_md: str | Path = "eval/benchmark_summary.md",
    skip_ragas: bool = False,
    metric_delay: float = DEFAULT_METRIC_DELAY_SECONDS,
    mode_delay: float = DEFAULT_MODE_DELAY_SECONDS,
) -> dict[str, Any]:
    """Run the full offline Dense vs Hybrid+Rerank evaluation and persist outputs."""
    pdf_file = Path(pdf_path)
    if not pdf_file.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_file}")

    questions = load_eval_set(eval_set_path, limit=limit)
    active_judge_provider = "skipped" if skip_ragas else resolve_judge_provider(judge_provider)
    resolved_judge_model = (
        None if skip_ragas else resolve_judge_model(active_judge_provider, judge_model)
    )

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
        dense_scores = None
        hybrid_scores = None
    else:
        logger.info(
            "Running RAGAS judge evaluation using provider=%s model=%s...",
            active_judge_provider,
            resolved_judge_model,
        )
        judge_llm, ragas_embeddings = build_ragas_judge_and_embeddings(
            judge_provider=active_judge_provider,
            embedding_model=embedding_model,
            judge_model=resolved_judge_model,
        )
        dense_answerable = [r for r in dense_records if r["category"] in ANSWERABLE_CATEGORIES]
        hybrid_answerable = [r for r in hybrid_records if r["category"] in ANSWERABLE_CATEGORIES]

        dense_scores = run_ragas_metrics(
            dense_answerable,
            judge_llm,
            ragas_embeddings,
            metric_delay=metric_delay,
        )
        if mode_delay > 0 and hybrid_answerable:
            time.sleep(mode_delay)
        hybrid_scores = run_ragas_metrics(
            hybrid_answerable,
            judge_llm,
            ragas_embeddings,
            metric_delay=metric_delay,
        )

    metadata = {
        "pdf_file": pdf_file.name,
        "doc_id": ingestion.doc_id,
        "parser_version": ingestion.parser_version,
        "page_count": ingestion.page_count,
        "chunk_count": ingestion.chunk_count,
        "eval_set": str(eval_set_path),
        "delay_seconds": delay,
    }
    if resolved_judge_model:
        metadata["judge_model"] = resolved_judge_model
    return _persist_outputs(
        dense_records=dense_records,
        hybrid_records=hybrid_records,
        dense_scores=dense_scores,
        hybrid_scores=hybrid_scores,
        metadata=metadata,
        active_judge_provider=active_judge_provider,
        output_json=output_json,
        output_md=output_md,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Offline RAG + Ablation Evaluation for DataDoc (Dense vs Hybrid+Rerank)."
    )
    parser.add_argument(
        "--pdf",
        default=None,
        help="Path to the PDF document to ingest and evaluate (required unless --score-only).",
    )
    parser.add_argument(
        "--score-only",
        action="store_true",
        help="Skip ingestion and generation; score saved responses with the fast single-call LLM judge.",
    )
    parser.add_argument(
        "--results-path",
        default="eval/results.json",
        help="Path to existing results.json when using --score-only (default: eval/results.json).",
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
        default=DEFAULT_DELAY_SECONDS,
        help=f"Delay in seconds between LLM calls (default: {DEFAULT_DELAY_SECONDS}).",
    )
    parser.add_argument(
        "--judge-provider",
        choices=["gemini", "groq"],
        default=None,
        help="LLM judge provider (auto-selected from .env if omitted).",
    )
    parser.add_argument(
        "--judge-model",
        default=None,
        help=(
            f"Optional judge model override (defaults to {config.DEFAULT_GROQ_MODEL} for groq, "
            f"{config.DEFAULT_GEMINI_MODEL} for gemini)."
        ),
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
        "--no-llm-judge",
        "--skip-ragas",
        dest="no_llm_judge",
        action="store_true",
        help="Skip LLM judging and compute deterministic ranking, refusal, and latency metrics only.",
    )
    args = parser.parse_args(argv)
    if not args.score_only and not args.pdf:
        parser.error("--pdf is required unless --score-only is specified.")
    return args


def main() -> None:
    args = parse_args()
    if args.score_only:
        run_score_only(
            results_path=args.results_path,
            judge_provider=args.judge_provider,
            judge_model=args.judge_model,
            delay=args.delay,
            output_json=args.output_json,
            output_md=args.output_md,
            no_llm_judge=args.no_llm_judge,
        )
    else:
        run_evaluation(
            pdf_path=args.pdf,
            eval_set_path=args.eval_set,
            limit=args.limit,
            delay=args.delay,
            judge_provider=args.judge_provider,
            judge_model=args.judge_model,
            output_json=args.output_json,
            output_md=args.output_md,
            skip_ragas=args.no_llm_judge,
        )


if __name__ == "__main__":
    main()
