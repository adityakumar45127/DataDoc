"""
DataDoc — Document Intelligence & Hybrid RAG Copilot (Streamlit UI).

Memory-safe entry point for Streamlit Community Cloud (~1 GB RAM limit):
- Caches SentenceTransformer embedding model, CrossEncoder reranker, and
  ChromaDB collection with @st.cache_resource so models load once per process.
- Streams uploaded PDFs in 1 MB chunks to disk during SHA-256 hashing without
  storing raw PDF bytes or full chunk lists in st.session_state.
- Provides a sidebar toggle between Hybrid + Rerank and Dense Only (Baseline),
  active LLM provider badge, per-stage latency metrics, and an expandable
  "View Sources" inspector.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from uuid import uuid4

import streamlit as st
from sentence_transformers import CrossEncoder, SentenceTransformer

import config
from src.ingestion import (
    BM25DocumentIndex,
    get_chroma_collection,
    ingest_pdf,
)
from src.retriever import RetrievalMode, query_document

st.set_page_config(
    page_title=config.APP_TITLE,
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Loading embedding model...")
def load_embedding_model() -> SentenceTransformer:
    """Load all-MiniLM-L6-v2 on CPU once per Streamlit worker process."""
    return SentenceTransformer(
        config.EMBEDDING_MODEL_NAME,
        device=config.MODEL_DEVICE,
    )


@st.cache_resource(show_spinner="Loading cross-encoder reranker...")
def load_reranker_model() -> CrossEncoder:
    """Load ms-marco-MiniLM-L-6-v2 on CPU once per Streamlit worker process."""
    return CrossEncoder(
        config.RERANKER_MODEL_NAME,
        device=config.MODEL_DEVICE,
    )


@st.cache_resource
def load_chroma_collection():
    """Initialize persistent ChromaDB collection once per worker process."""
    return get_chroma_collection(
        persist_path=config.CHROMA_DB_PATH,
        collection_name=config.CHROMA_COLLECTION_NAME,
    )


@st.cache_resource(max_entries=3)
def load_bm25_index_cached(doc_id: str) -> BM25DocumentIndex:
    """Load persisted per-document BM25 index with bounded LRU cache."""
    return BM25DocumentIndex.load(doc_id=doc_id, bm25_dir=config.BM25_INDEX_DIR)


def save_uploaded_pdf_streaming(uploaded_pdf) -> tuple[str, Path]:
    """Stream uploaded PDF to disk in 1 MB chunks while computing SHA-256."""
    upload_dir = Path(config.UPLOAD_DIR)
    upload_dir.mkdir(parents=True, exist_ok=True)

    hasher = hashlib.sha256()
    tmp_path = upload_dir / f"tmp_{uuid4().hex}.pdf"
    uploaded_pdf.seek(0)

    with open(tmp_path, "wb") as out_fh:
        while block := uploaded_pdf.read(1024 * 1024):
            hasher.update(block)
            out_fh.write(block)

    doc_id = hasher.hexdigest()
    final_path = upload_dir / f"{doc_id}.pdf"
    if final_path.exists():
        tmp_path.unlink(missing_ok=True)
    else:
        tmp_path.replace(final_path)

    return doc_id, final_path


def _format_score(value: float | None, precision: int = 4) -> str:
    if value is None:
        return "—"
    return f"{value:.{precision}f}"


def _render_provider_badge(provider: str, model: str) -> None:
    color_map = {
        "Gemini": ("#0f5132", "#d1e7dd"),
        "Groq": ("#084298", "#cfe2ff"),
        "Ollama": ("#664d03", "#fff3cd"),
        "None": ("#41464b", "#e2e3e5"),
    }
    fg, bg = color_map.get(provider, ("#41464b", "#e2e3e5"))
    st.markdown(
        f"""
        <div style="display:inline-flex;align-items:center;gap:8px;padding:4px 12px;
                    border-radius:999px;background:{bg};color:{fg};font-size:0.85rem;
                    font-weight:600;margin-bottom:8px;">
            <span>LLM Provider: {provider}</span>
            <span style="opacity:0.75;font-weight:500;">({model})</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


# Session State Initialization (kept intentionally lean for Streamlit Cloud RAM)
if "rag_documents" not in st.session_state:
    st.session_state.rag_documents = {}

if "previous_selected_document" not in st.session_state:
    st.session_state.previous_selected_document = None

if "rag_question" not in st.session_state:
    st.session_state.rag_question = ""

if "rag_responses" not in st.session_state:
    st.session_state.rag_responses = {}


# Sidebar
with st.sidebar:
    st.title(config.APP_NAME)
    st.caption("Document Intelligence & Hybrid RAG Copilot")
    st.divider()

    st.subheader("Retrieval Settings")
    retrieval_choice = st.radio(
        "Retrieval Mode",
        options=["Hybrid + Rerank", "Dense Only (Baseline)"],
        index=0,
        help=(
            "Hybrid + Rerank merges top-20 ChromaDB dense and top-20 BM25 results "
            "via RRF (k=60), then reranks top-10 with Cross-Encoder on CPU to top-5. "
            "Dense Only returns top-5 ChromaDB vector matches."
        ),
    )
    retrieval_mode: RetrievalMode = (
        "hybrid" if retrieval_choice == "Hybrid + Rerank" else "dense"
    )
    st.divider()

    st.subheader("RAG Stack")
    st.success("Hybrid Pipeline Ready")
    st.caption(f"Dense: {config.EMBEDDING_MODEL_NAME} (CPU)")
    st.caption("Sparse: BM25Okapi (alphanumeric)")
    st.caption("Fusion: RRF (k=60)")
    st.caption(f"Reranker: {config.RERANKER_MODEL_NAME} (CPU)")
    st.caption("LLM Router: Gemini → Groq → Ollama")
    st.divider()
    st.caption(f"{config.APP_NAME} v{config.APP_VERSION}")


# Hero Header
left, right = st.columns([4.5, 1.5])
with left:
    st.title(config.APP_NAME)
    st.subheader(config.APP_TITLE)
    st.caption(
        "Upload multi-page PDFs and ask strictly grounded questions with "
        "page-level citations, hybrid retrieval, and cross-encoder reranking."
    )

with right:
    st.metric("Retrieval Mode", "Hybrid" if retrieval_mode == "hybrid" else "Dense")

st.divider()

# Document Upload
st.header("Document Intelligence")
uploaded_pdfs = st.file_uploader(
    "Upload your PDF files",
    type=["pdf"],
    accept_multiple_files=True,
    key="pdf_uploader",
)

if uploaded_pdfs:
    embedding_model = load_embedding_model()
    collection = load_chroma_collection()

    for uploaded_pdf in uploaded_pdfs:
        doc_id, pdf_path = save_uploaded_pdf_streaming(uploaded_pdf)
        existing_meta = st.session_state.rag_documents.get(doc_id)
        if not existing_meta or existing_meta.get("parser_version") != config.PARSER_VERSION:
            with st.spinner(f"Indexing {uploaded_pdf.name}..."):
                try:
                    result = ingest_pdf(
                        pdf_path=pdf_path,
                        doc_id=doc_id,
                        source_file=uploaded_pdf.name,
                        collection=collection,
                        embedding_model=embedding_model,
                        bm25_dir=config.BM25_INDEX_DIR,
                    )
                except Exception as exc:
                    st.error(f"Could not process {uploaded_pdf.name}.")
                    st.caption(f"Reason: {exc}")
                    continue

            st.session_state.rag_documents[doc_id] = {
                "doc_id": result.doc_id,
                "source_file": result.source_file,
                "page_count": result.page_count,
                "chunk_count": result.chunk_count,
                "preview_page": result.preview_page,
                "preview_text": result.preview_text,
                "parser_version": result.parser_version,
            }
            st.success(f"{uploaded_pdf.name} indexed ({result.chunk_count} chunks).")


# Document Workspace & Q&A
if st.session_state.rag_documents:
    st.subheader("Document Workspace")

    doc_ids = list(st.session_state.rag_documents.keys())
    doc_labels = [
        st.session_state.rag_documents[did]["source_file"] for did in doc_ids
    ]

    selected_label = st.selectbox(
        "Select a document",
        options=doc_labels,
        key="selected_document",
    )
    selected_idx = doc_labels.index(selected_label)
    selected_doc_id = doc_ids[selected_idx]
    selected_doc = st.session_state.rag_documents[selected_doc_id]

    if (
        st.session_state.previous_selected_document is not None
        and st.session_state.previous_selected_document != selected_doc_id
    ):
        st.session_state.rag_question = ""
    st.session_state.previous_selected_document = selected_doc_id

    # Document KPIs
    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    with kpi1:
        st.metric("Document", selected_doc["source_file"])
    with kpi2:
        st.metric("Pages", selected_doc["page_count"])
    with kpi3:
        st.metric("Chunks", selected_doc["chunk_count"])
    with kpi4:
        st.metric("Documents Loaded", len(st.session_state.rag_documents))

    with st.expander("Preview Extracted Content"):
        st.write(f"**Page:** {selected_doc['preview_page']}")
        st.text_area(
            "First extracted chunk",
            selected_doc["preview_text"],
            height=200,
            disabled=True,
        )

    st.subheader("Ask Your Document")
    st.caption(
        "Answers are strictly grounded in retrieved chunks with [Page X] citations."
    )

    question = st.text_input(
        "Your question",
        key="rag_question",
        placeholder="Example: What does section 4.2(b) specify?",
        label_visibility="collapsed",
    )

    ask_btn = st.button(
        "Ask Question",
        type="primary",
        use_container_width=True,
    )

    if ask_btn:
        if not question.strip():
            st.warning("Please enter a question first.")
        else:
            try:
                embedding_model = load_embedding_model()
                collection = load_chroma_collection()
                bm25_index = load_bm25_index_cached(selected_doc_id)
                reranker = load_reranker_model() if retrieval_mode == "hybrid" else None

                with st.spinner("Retrieving context and generating grounded answer..."):
                    rag_result = query_document(
                        question=question,
                        doc_id=selected_doc_id,
                        retrieval_mode=retrieval_mode,
                        collection=collection,
                        bm25_index=bm25_index,
                        embedding_model=embedding_model,
                        reranker=reranker,
                    )

                st.session_state.rag_responses[selected_doc_id] = {
                    "answer": rag_result.answer,
                    "provider": rag_result.provider,
                    "model": rag_result.model,
                    "retrieval_mode": rag_result.retrieval_mode,
                    "latencies": {
                        "retrieval_ms": rag_result.latencies.retrieval_ms,
                        "rerank_ms": rag_result.latencies.rerank_ms,
                        "llm_ms": rag_result.latencies.llm_ms,
                        "total_ms": rag_result.latencies.total_ms,
                    },
                    "attempts": rag_result.attempts,
                    "sources": [
                        {
                            "chunk_id": s.chunk_id,
                            "page_number": s.page_number,
                            "source_file": s.source_file,
                            "text": s.text,
                            "dense_score": s.dense_score,
                            "bm25_score": s.bm25_score,
                            "rrf_score": s.rrf_score,
                            "rerank_score": s.rerank_score,
                        }
                        for s in rag_result.sources
                    ],
                }
            except Exception as exc:
                st.error("Unable to generate an answer.")
                st.caption(f"Reason: {exc}")

    # Render latest response for the selected document
    latest = st.session_state.rag_responses.get(selected_doc_id)
    if latest:
        st.subheader("AI Answer")
        _render_provider_badge(latest["provider"], latest["model"])

        with st.container(border=True):
            st.write(latest["answer"])

        # Per-stage latency display
        lat = latest["latencies"]
        l1, l2, l3, l4 = st.columns(4)
        with l1:
            st.metric("Retrieval", f"{lat['retrieval_ms']:.1f} ms")
        with l2:
            st.metric("Rerank", f"{lat['rerank_ms']:.1f} ms")
        with l3:
            st.metric("LLM", f"{lat['llm_ms']:.1f} ms")
        with l4:
            st.metric("Total", f"{lat['total_ms']:.1f} ms")

        # Expandable Source Viewer
        sources = latest["sources"]
        cited_pages = sorted({s["page_number"] for s in sources})
        pages_summary = ", ".join(f"Page {p}" for p in cited_pages) if cited_pages else "None"

        with st.expander(f"View Sources ({len(sources)} chunks • {pages_summary})", expanded=False):
            if not sources:
                st.info("No matching document chunks were retrieved.")
            else:
                for idx, src in enumerate(sources, start=1):
                    score_parts = [f"**Page {src['page_number']}**"]
                    if src["rerank_score"] is not None:
                        score_parts.append(f"Rerank: `{_format_score(src['rerank_score'])}`")
                    if src["rrf_score"] is not None:
                        score_parts.append(f"RRF: `{_format_score(src['rrf_score'])}`")
                    if src["dense_score"] is not None:
                        score_parts.append(f"Dense: `{_format_score(src['dense_score'])}`")
                    if src["bm25_score"] is not None:
                        score_parts.append(f"BM25: `{_format_score(src['bm25_score'], 2)}`")

                    st.markdown(f"**Source {idx}** — " + " | ".join(score_parts))
                    st.caption(f"Chunk ID: `{src['chunk_id']}` • File: `{src['source_file']}`")
                    st.text(src["text"])
                    if idx < len(sources):
                        st.divider()

        # Expandable Router Diagnostics
        attempts = latest.get("attempts") or []
        with st.expander("Router Diagnostics", expanded=False):
            if not attempts:
                st.caption("No LLM router attempts were needed for this response.")
            else:
                for att in attempts:
                    status = att.get("status", "unknown")
                    provider_name = att.get("provider", "Unknown")
                    model_name = att.get("model", "")
                    reason = att.get("reason") or "ok"
                    latency_val = att.get("latency_ms", 0.0)
                    detail = att.get("detail") or ""

                    st.markdown(
                        f"**{provider_name}** (`{model_name}`) — "
                        f"`{status}` | Reason: `{reason}` | `{latency_val:.1f} ms`"
                    )
                    if detail and status != "success":
                        st.caption(detail)
else:
    st.info("Upload one or more PDF files above to start document question answering.")

# Footer
st.divider()
footer_left, footer_right = st.columns([5, 1])
with footer_left:
    st.caption(config.APP_TITLE)
with footer_right:
    st.caption(f"v{config.APP_VERSION}")
