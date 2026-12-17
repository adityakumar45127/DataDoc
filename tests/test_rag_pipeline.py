"""
Offline verification suite for DataDoc's refactored Hybrid RAG pipeline.

Covers:
1. Regex alphanumeric BM25 tokenizer (decimals, SKUs, acronyms, section refs like 4.2(b)).
2. Deterministic chunk IDs and required chunk metadata (chunk_id, doc_id, source_file, page_number).
3. Per-document BM25Okapi indexing and save/load round-trip.
4. RRF fusion (k=60) + configurable retrieval modes (dense vs hybrid + rerank) + latency fields.
5. Grounded RAG prompt formatting (inline [Page X] instructions and exact refusal text).
6. Gemini -> Groq -> Ollama fallback router with structured logging (provider, reason, latency_ms).
"""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path
from types import SimpleNamespace

import chromadb
import numpy as np
import pytest

import config
from src.ingestion import (
    BM25DocumentIndex,
    DocumentChunk,
    ingest_pdf,
    make_chunk_id,
    sanitize_extracted_text,
    tokenize_for_bm25,
)
from src.prompts import REFUSAL_TEXT, build_rag_messages
from src.retriever import (
    RetrievedChunk,
    query_document,
    reciprocal_rank_fusion,
    retrieve_chunks,
)
from src.router import LLMRouter, ProviderSpec


class _DummyEmbedder:
    """Deterministic lightweight embedder for fast offline pipeline tests."""

    def encode(self, texts, **kwargs):
        single = isinstance(texts, str)
        items = [texts] if single else list(texts)
        vectors = []
        for txt in items:
            low = txt.lower()
            v = np.array(
                [
                    1.0 if "4.2(b)" in low or "compliance" in low else 0.1,
                    1.0 if "sku-409a" in low or "3.14" in low else 0.1,
                    1.0 if "revenue" in low or "ebitda" in low else 0.1,
                    float(len(low) % 17 + 1) / 20.0,
                ],
                dtype=np.float32,
            )
            norm = np.linalg.norm(v)
            vectors.append(v / (norm if norm > 0 else 1.0))
        arr = np.vstack(vectors)
        return arr[0] if single else arr


class _DummyReranker:
    """Lightweight deterministic CrossEncoder stand-in."""

    def predict(self, pairs, **kwargs):
        scores = []
        for query, doc in pairs:
            q_tokens = set(tokenize_for_bm25(query))
            d_tokens = set(tokenize_for_bm25(doc))
            overlap = len(q_tokens & d_tokens)
            scores.append(float(overlap) + (0.01 if "4.2(b)" in doc.lower() else 0.0))
        return np.array(scores, dtype=np.float32)


def test_alphanumeric_tokenizer_preserves_special_tokens():
    text = "Per Section 4.2(b), SKU-409A costs $1,250.50 with 3.14% EBITDA margin."
    tokens = tokenize_for_bm25(text)
    assert "4.2(b)" in tokens
    assert "sku-409a" in tokens
    assert "1250.50" in tokens
    assert "3.14" in tokens
    assert "ebitda" in tokens


def test_deterministic_chunk_ids_and_metadata():
    cid_1 = make_chunk_id("doc1234567890ab", 3, 0, "Sample chunk text.")
    cid_2 = make_chunk_id("doc1234567890ab", 3, 0, "Sample chunk text.")
    cid_diff_page = make_chunk_id("doc1234567890ab", 4, 0, "Sample chunk text.")
    cid_diff_idx = make_chunk_id("doc1234567890ab", 3, 1, "Sample chunk text.")

    assert cid_1 == cid_2
    assert cid_1 != cid_diff_page
    assert cid_1 != cid_diff_idx

    chunk = DocumentChunk(
        chunk_id=cid_1,
        doc_id="doc1234567890ab",
        source_file="report.pdf",
        page_number=3,
        text="Sample chunk text.",
    )
    assert chunk.to_metadata() == {
        "chunk_id": cid_1,
        "doc_id": "doc1234567890ab",
        "source_file": "report.pdf",
        "page_number": 3,
        "parser_version": config.PARSER_VERSION,
    }


def test_sanitize_decodes_hex_glyphs_and_fixes_linebreaks():
    glyph_encoded = "/G63/G6F/G6E/G64/G69/G74/G69/G6F/G6E"
    assert sanitize_extracted_text(glyph_encoded) == "condition"

    noisy = (
        "An unautho-\nrized   access   under   Section 4.2(b)  "
        "for SKU-409A\u00a0with  y = 2.5x + 1.05\n\n\n\nviolates /G63/G6F/G6E/G64/G69/G74/G69/G6F/G6E."
    )
    cleaned = sanitize_extracted_text(noisy)
    assert "unauthorized" in cleaned
    assert "Section 4.2(b)" in cleaned
    assert "SKU-409A" in cleaned
    assert "y = 2.5x + 1.05" in cleaned
    assert "violates condition." in cleaned
    assert "   " not in cleaned
    assert "\n\n\n" not in cleaned


def test_stale_parser_version_triggers_reindexing():
    sample_pdf = Path("tests/sample.pdf")
    if not sample_pdf.exists():
        pytest.skip("tests/sample.pdf not present")

    with tempfile.TemporaryDirectory() as tmpdir:
        client = chromadb.EphemeralClient()
        collection = client.get_or_create_collection(
            name="test_reparse",
            metadata={"hnsw:space": "cosine"},
        )
        embedder = _DummyEmbedder()

        # Seed a stale v1 chunk for the same doc_id
        collection.upsert(
            ids=["stale_1"],
            documents=["/G63/G6F/G6E broken text"],
            embeddings=[embedder.encode("stale").tolist()],
            metadatas=[
                {
                    "chunk_id": "stale_1",
                    "doc_id": "doc_stale",
                    "source_file": "sample.pdf",
                    "page_number": 1,
                    "parser_version": "v1_pypdf",
                }
            ],
        )

        res = ingest_pdf(
            pdf_path=sample_pdf,
            doc_id="doc_stale",
            source_file="sample.pdf",
            collection=collection,
            embedding_model=embedder,
            bm25_dir=tmpdir,
        )
        assert res.skipped_reembed is False
        assert res.parser_version == config.PARSER_VERSION
        stored = collection.get(where={"doc_id": "doc_stale"}, include=["metadatas"])
        assert "stale_1" not in stored["ids"]
        assert all(
            m["parser_version"] == config.PARSER_VERSION
            for m in stored["metadatas"]
        )


def test_bm25_index_search_and_persistence():
    chunks = [
        DocumentChunk("c1", "doc1", "policy.pdf", 1, "Section 4.2(b) defines retention."),
        DocumentChunk("c2", "doc1", "policy.pdf", 2, "SKU-409A inventory level is 3.14 units."),
    ]
    index = BM25DocumentIndex(doc_id="doc1", chunks=chunks)

    hits = index.search("What is in 4.2(b)?", top_k=5)
    assert len(hits) >= 1
    assert hits[0][0].chunk_id == "c1"
    assert hits[0][0].page_number == 1

    exact_hits = index.search("4.2(b)", top_k=5)
    assert len(exact_hits) == 1
    assert exact_hits[0][0].chunk_id == "c1"

    with tempfile.TemporaryDirectory() as tmpdir:
        index.save(tmpdir)
        loaded = BM25DocumentIndex.load("doc1", bm25_dir=tmpdir)
        loaded_hits = loaded.search("SKU-409A", top_k=5)
        assert len(loaded_hits) == 1
        assert loaded_hits[0][0].chunk_id == "c2"


def test_rrf_fusion_and_configurable_retrieval():
    dense = [
        RetrievedChunk("c1", "doc1", "a.pdf", 1, "alpha", dense_score=0.9, dense_rank=1),
        RetrievedChunk("c2", "doc1", "a.pdf", 2, "beta", dense_score=0.8, dense_rank=2),
    ]
    bm25 = [
        RetrievedChunk("c2", "doc1", "a.pdf", 2, "beta", bm25_score=3.2, bm25_rank=1),
        RetrievedChunk("c3", "doc1", "a.pdf", 3, "gamma", bm25_score=2.1, bm25_rank=2),
    ]
    fused = reciprocal_rank_fusion(dense, bm25, k=60, top_n=15)
    # c2 appears in both lists (rank 2 + rank 1), so it gets highest RRF score
    assert fused[0].chunk_id == "c2"
    assert fused[0].rrf_score == round((1.0 / 62) + (1.0 / 61), 6)
    assert config.RERANK_CANDIDATE_TOP_K == 10


def test_end_to_end_dense_and_hybrid_with_sample_pdf():
    sample_pdf = Path("tests/sample.pdf")
    if not sample_pdf.exists():
        pytest.skip("tests/sample.pdf not present")

    with tempfile.TemporaryDirectory() as tmpdir:
        client = chromadb.EphemeralClient()
        collection = client.get_or_create_collection(
            name="test_chunks",
            metadata={"hnsw:space": "cosine"},
        )
        embedder = _DummyEmbedder()
        reranker = _DummyReranker()

        ingest_res = ingest_pdf(
            pdf_path=sample_pdf,
            doc_id="sample_doc_001",
            source_file="sample.pdf",
            collection=collection,
            embedding_model=embedder,
            bm25_dir=tmpdir,
        )
        assert ingest_res.page_count >= 1
        assert ingest_res.chunk_count >= 1
        assert ingest_res.preview_page >= 1

        dense_chunks, d_ret_ms, d_rerank_ms = retrieve_chunks(
            query="What is discussed in this document?",
            doc_id="sample_doc_001",
            retrieval_mode="dense",
            collection=collection,
            bm25_index=ingest_res.bm25_index,
            embedding_model=embedder,
            bm25_dir=tmpdir,
        )
        assert 1 <= len(dense_chunks) <= 5
        assert d_ret_ms >= 0.0
        assert d_rerank_ms == 0.0
        assert all(c.doc_id == "sample_doc_001" for c in dense_chunks)
        assert all(c.page_number >= 1 for c in dense_chunks)

        mock_router = LLMRouter(
            providers=[
                ProviderSpec(
                    name="Gemini",
                    model="mock-gemini",
                    factory=lambda: SimpleNamespace(
                        invoke=lambda msgs: SimpleNamespace(content="Grounded summary [Page 1].")
                    ),
                )
            ]
        )

        rag_res = query_document(
            question="What is discussed in this document?",
            doc_id="sample_doc_001",
            retrieval_mode="hybrid",
            collection=collection,
            bm25_index=ingest_res.bm25_index,
            embedding_model=embedder,
            reranker=reranker,
            router=mock_router,
            bm25_dir=tmpdir,
        )
        assert rag_res.provider == "Gemini"
        assert rag_res.retrieval_mode == "hybrid"
        assert 1 <= len(rag_res.sources) <= 5
        assert rag_res.latencies.retrieval_ms >= 0.0
        assert rag_res.latencies.rerank_ms >= 0.0
        assert rag_res.latencies.llm_ms >= 0.0
        assert rag_res.latencies.total_ms >= 0.0
        assert all(s.rerank_score is not None for s in rag_res.sources)


def test_prompt_enforces_citations_and_strict_refusal():
    chunks = [
        RetrievedChunk("c1", "d1", "doc.pdf", 7, "Operating income was $4.2M."),
    ]
    messages = build_rag_messages("What was operating income?", chunks)
    assert "[Page X]" in messages[0].content
    assert REFUSAL_TEXT in messages[0].content
    assert "Page 7" in messages[1].content


def test_router_fallback_and_structured_logging(caplog):
    def _failing_gemini():
        def _invoke(_):
            raise RuntimeError("429 ResourceExhausted: rate limit exceeded")

        return SimpleNamespace(invoke=_invoke)

    def _working_groq():
        return SimpleNamespace(
            invoke=lambda _: SimpleNamespace(content=REFUSAL_TEXT)
        )

    router = LLMRouter(
        providers=[
            ProviderSpec("Gemini", "gemini-3.5-flash-lite", _failing_gemini),
            ProviderSpec("Groq", "openai/gpt-oss-120b", _working_groq),
            ProviderSpec("Ollama", "llama3.2", lambda: None),
        ]
    )

    with caplog.at_level(logging.INFO, logger="datadoc.router"):
        res = router.generate("test prompt")

    # Strict refusal from Groq must be accepted without cascading to Ollama.
    assert res.text == REFUSAL_TEXT
    assert res.provider == "Groq"
    assert res.latency_ms >= 0.0
    assert res.attempts[0]["reason"] == "rate_limit"
    assert res.attempts[1]["status"] == "success"
    assert any("rate_limit" in rec.message for rec in caplog.records)
    assert any("provider=Groq" in rec.message for rec in caplog.records)
