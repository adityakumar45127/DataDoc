"""
Configurable Hybrid RAG Retriever, RRF Fusion, Cross-Encoder Reranker & QA Pipeline.

Supports two retrieval modes:
- "dense": Baseline ChromaDB vector search returning top-5 chunks.
- "hybrid" (default):
    1. Top-20 dense chunks from ChromaDB + top-20 sparse chunks from BM25.
    2. Reciprocal Rank Fusion (RRF, k=60) keyed by chunk_id.
    3. CPU-pinned CrossEncoder (cross-encoder/ms-marco-MiniLM-L-6-v2) reranking
       of top-10 fused candidates down to top-5 chunks.

Measures per-stage latencies (retrieval_ms, rerank_ms, llm_ms, total_ms) and
can be imported directly by both Streamlit app.py and offline evaluation scripts.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import chromadb
from sentence_transformers import CrossEncoder, SentenceTransformer

import config
from src.ingestion import (
    BM25DocumentIndex,
    get_chroma_collection,
    get_embedding_model,
)
from src.prompts import REFUSAL_TEXT, build_rag_messages
from src.router import LLMRouter, generate_with_fallback

RetrievalMode = Literal["hybrid", "dense"]

_reranker_singleton: CrossEncoder | None = None


def get_reranker_model(
    model_name: str = config.RERANKER_MODEL_NAME,
    device: str = config.MODEL_DEVICE,
) -> CrossEncoder:
    """Return a lazy-loaded, CPU-pinned CrossEncoder singleton."""
    global _reranker_singleton
    if _reranker_singleton is None:
        _reranker_singleton = CrossEncoder(model_name, device=device)
    return _reranker_singleton


@dataclass(slots=True)
class RetrievedChunk:
    """Chunk returned by dense or hybrid+rerank retrieval with provenance scores."""

    chunk_id: str
    doc_id: str
    source_file: str
    page_number: int
    text: str
    dense_score: float | None = None
    dense_rank: int | None = None
    bm25_score: float | None = None
    bm25_rank: int | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None


@dataclass(slots=True)
class LatencyBreakdown:
    """Per-stage latency measurements in milliseconds."""

    retrieval_ms: float
    rerank_ms: float
    llm_ms: float
    total_ms: float


@dataclass
class RAGResponse:
    """Complete end-to-end RAG answer payload with sources, provider, and timings."""

    answer: str
    sources: list[RetrievedChunk]
    provider: str
    model: str
    retrieval_mode: RetrievalMode
    latencies: LatencyBreakdown
    attempts: list[dict[str, Any]] = field(default_factory=list)


def _query_dense_candidates(
    collection: chromadb.Collection,
    query_embedding: list[float],
    doc_id: str | None,
    top_k: int,
) -> list[RetrievedChunk]:
    """Query ChromaDB safely, clamping n_results to available chunk count."""
    where_filter = {"doc_id": doc_id} if doc_id is not None else None

    if where_filter is not None:
        existing = collection.get(where=where_filter, include=[])
        available = len(existing.get("ids") or [])
    else:
        available = collection.count()

    if available == 0 or top_k <= 0:
        return []

    n_results = min(top_k, available)
    query_kwargs: dict[str, Any] = {
        "query_embeddings": [query_embedding],
        "n_results": n_results,
        "include": ["documents", "metadatas", "distances"],
    }
    if where_filter is not None:
        query_kwargs["where"] = where_filter

    raw = collection.query(**query_kwargs)
    ids = (raw.get("ids") or [[]])[0]
    docs = (raw.get("documents") or [[]])[0]
    metas = (raw.get("metadatas") or [[]])[0]
    dists = (raw.get("distances") or [[]])[0]

    candidates: list[RetrievedChunk] = []
    for rank, (cid, doc_text, meta, dist) in enumerate(
        zip(ids, docs, metas, dists), start=1
    ):
        meta = meta or {}
        cosine_sim = round(1.0 - float(dist), 6) if dist is not None else None
        candidates.append(
            RetrievedChunk(
                chunk_id=str(meta.get("chunk_id") or cid),
                doc_id=str(meta.get("doc_id") or doc_id or ""),
                source_file=str(meta.get("source_file") or "unknown"),
                page_number=int(meta.get("page_number") or 0),
                text=str(doc_text or ""),
                dense_score=cosine_sim,
                dense_rank=rank,
            )
        )
    return candidates


def reciprocal_rank_fusion(
    dense_results: list[RetrievedChunk],
    bm25_results: list[RetrievedChunk],
    k: int = config.RRF_K,
    top_n: int = config.RERANK_CANDIDATE_TOP_K,
) -> list[RetrievedChunk]:
    """
    Merge dense and sparse ranked lists using Reciprocal Rank Fusion keyed by chunk_id.

    RRF(d) = sum(1 / (k + rank_i(d))) with 1-indexed ranks and default k = 60.
    """
    fused_by_id: dict[str, RetrievedChunk] = {}
    rrf_scores: dict[str, float] = {}
    best_rank: dict[str, int] = {}

    for rank, item in enumerate(dense_results, start=1):
        cid = item.chunk_id
        fused_by_id[cid] = item
        rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (1.0 / (k + rank))
        best_rank[cid] = min(best_rank.get(cid, rank), rank)

    for rank, item in enumerate(bm25_results, start=1):
        cid = item.chunk_id
        if cid in fused_by_id:
            existing = fused_by_id[cid]
            existing.bm25_score = item.bm25_score
            existing.bm25_rank = rank
        else:
            fused_by_id[cid] = item
        rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (1.0 / (k + rank))
        best_rank[cid] = min(best_rank.get(cid, rank), rank)

    ordered_ids = sorted(
        fused_by_id.keys(),
        key=lambda cid: (-rrf_scores[cid], best_rank[cid], cid),
    )

    fused_chunks: list[RetrievedChunk] = []
    for cid in ordered_ids[:top_n]:
        chunk = fused_by_id[cid]
        chunk.rrf_score = round(rrf_scores[cid], 6)
        fused_chunks.append(chunk)
    return fused_chunks


def retrieve_chunks(
    query: str,
    doc_id: str | None = None,
    retrieval_mode: RetrievalMode = "hybrid",
    collection: chromadb.Collection | None = None,
    bm25_index: BM25DocumentIndex | None = None,
    embedding_model: SentenceTransformer | None = None,
    reranker: CrossEncoder | None = None,
    persist_path: str | Path = config.CHROMA_DB_PATH,
    collection_name: str = config.CHROMA_COLLECTION_NAME,
    bm25_dir: str | Path = config.BM25_INDEX_DIR,
    top_k: int = config.FINAL_TOP_K,
) -> tuple[list[RetrievedChunk], float, float]:
    """
    Retrieve top chunks for a query in either 'dense' or 'hybrid' mode.

    Returns (chunks, retrieval_ms, rerank_ms).
    """
    if retrieval_mode not in ("hybrid", "dense"):
        raise ValueError(
            f"Unsupported retrieval_mode={retrieval_mode!r}. Expected 'hybrid' or 'dense'."
        )

    cleaned_query = query.strip()
    if not cleaned_query:
        return [], 0.0, 0.0

    target_collection = collection or get_chroma_collection(
        persist_path=persist_path,
        collection_name=collection_name,
    )
    embed_model = embedding_model or get_embedding_model()

    t_retrieval_start = time.perf_counter()
    query_embedding = embed_model.encode(
        cleaned_query,
        show_progress_bar=False,
        convert_to_numpy=True,
    ).tolist()

    if retrieval_mode == "dense":
        dense_top = _query_dense_candidates(
            collection=target_collection,
            query_embedding=query_embedding,
            doc_id=doc_id,
            top_k=top_k,
        )
        retrieval_ms = round((time.perf_counter() - t_retrieval_start) * 1000, 2)
        return dense_top, retrieval_ms, 0.0

    # Hybrid retrieval: top-20 dense + top-20 BM25 -> RRF (k=60) -> top-10 -> CrossEncoder top-5
    dense_candidates = _query_dense_candidates(
        collection=target_collection,
        query_embedding=query_embedding,
        doc_id=doc_id,
        top_k=config.HYBRID_CANDIDATE_TOP_K,
    )

    active_bm25 = bm25_index
    if active_bm25 is None and doc_id is not None:
        try:
            active_bm25 = BM25DocumentIndex.load(doc_id=doc_id, bm25_dir=bm25_dir)
        except FileNotFoundError:
            active_bm25 = None

    bm25_candidates: list[RetrievedChunk] = []
    if active_bm25 is not None:
        raw_bm25 = active_bm25.search(
            cleaned_query,
            top_k=config.HYBRID_CANDIDATE_TOP_K,
        )
        for rank, (chunk, score) in enumerate(raw_bm25, start=1):
            bm25_candidates.append(
                RetrievedChunk(
                    chunk_id=chunk.chunk_id,
                    doc_id=chunk.doc_id,
                    source_file=chunk.source_file,
                    page_number=chunk.page_number,
                    text=chunk.text,
                    bm25_score=round(score, 6),
                    bm25_rank=rank,
                )
            )

    fused_candidates = reciprocal_rank_fusion(
        dense_results=dense_candidates,
        bm25_results=bm25_candidates,
        k=config.RRF_K,
        top_n=config.RERANK_CANDIDATE_TOP_K,
    )
    retrieval_ms = round((time.perf_counter() - t_retrieval_start) * 1000, 2)

    if not fused_candidates:
        return [], retrieval_ms, 0.0

    t_rerank_start = time.perf_counter()
    active_reranker = reranker or get_reranker_model()
    pairs = [(cleaned_query, cand.text) for cand in fused_candidates]
    rerank_scores = active_reranker.predict(pairs, show_progress_bar=False)

    for cand, score in zip(fused_candidates, rerank_scores):
        cand.rerank_score = round(float(score), 6)

    fused_candidates.sort(
        key=lambda item: (
            item.rerank_score if item.rerank_score is not None else float("-inf"),
            item.rrf_score if item.rrf_score is not None else 0.0,
        ),
        reverse=True,
    )
    rerank_ms = round((time.perf_counter() - t_rerank_start) * 1000, 2)

    return fused_candidates[:top_k], retrieval_ms, rerank_ms


def query_document(
    question: str,
    doc_id: str | None = None,
    retrieval_mode: RetrievalMode = "hybrid",
    collection: chromadb.Collection | None = None,
    bm25_index: BM25DocumentIndex | None = None,
    embedding_model: SentenceTransformer | None = None,
    reranker: CrossEncoder | None = None,
    router: LLMRouter | None = None,
    persist_path: str | Path = config.CHROMA_DB_PATH,
    collection_name: str = config.CHROMA_COLLECTION_NAME,
    bm25_dir: str | Path = config.BM25_INDEX_DIR,
    top_k: int = config.FINAL_TOP_K,
) -> RAGResponse:
    """
    Execute the complete RAG pipeline: retrieval (+ reranking) -> grounded LLM answer.

    Returns RAGResponse containing answer, cited source chunks, active LLM provider,
    and per-stage latencies (retrieval_ms, rerank_ms, llm_ms, total_ms).
    """
    t_total_start = time.perf_counter()

    sources, retrieval_ms, rerank_ms = retrieve_chunks(
        query=question,
        doc_id=doc_id,
        retrieval_mode=retrieval_mode,
        collection=collection,
        bm25_index=bm25_index,
        embedding_model=embedding_model,
        reranker=reranker,
        persist_path=persist_path,
        collection_name=collection_name,
        bm25_dir=bm25_dir,
        top_k=top_k,
    )

    if not sources:
        total_ms = round((time.perf_counter() - t_total_start) * 1000, 2)
        return RAGResponse(
            answer=REFUSAL_TEXT,
            sources=[],
            provider="None",
            model="none",
            retrieval_mode=retrieval_mode,
            latencies=LatencyBreakdown(
                retrieval_ms=retrieval_ms,
                rerank_ms=rerank_ms,
                llm_ms=0.0,
                total_ms=total_ms,
            ),
        )

    messages = build_rag_messages(question=question, chunks=sources)
    llm_result = generate_with_fallback(messages, router=router)
    total_ms = round((time.perf_counter() - t_total_start) * 1000, 2)

    return RAGResponse(
        answer=llm_result.text,
        sources=sources,
        provider=llm_result.provider,
        model=llm_result.model,
        retrieval_mode=retrieval_mode,
        latencies=LatencyBreakdown(
            retrieval_ms=retrieval_ms,
            rerank_ms=rerank_ms,
            llm_ms=llm_result.latency_ms,
            total_ms=total_ms,
        ),
        attempts=llm_result.attempts,
    )
