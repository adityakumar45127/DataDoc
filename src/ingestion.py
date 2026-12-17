"""
PDF Ingestion, Text Sanitization, Deterministic Chunking, ChromaDB & BM25 Indexing.

Designed for memory efficiency on Streamlit Community Cloud (~1 GB RAM) and
reliable handling of large typeset PDFs (60MB+ / 600+ pages):
- Extracts PDF pages sequentially via PyMuPDF (fitz) for clean word spacing.
- Sanitizes extracted text: decodes /GXX hex glyph escapes into printable ASCII
  (0x20-0x7E), repairs hyphenated line breaks, and collapses redundant whitespace
  while keeping numbers, equations, SKUs, and section references like 4.2(b) intact.
- Splits text via LangChain RecursiveCharacterTextSplitter with deterministic
  chunk IDs and parser-versioned metadata (chunk_id, doc_id, source_file,
  page_number, parser_version).
- Batch-encodes dense vectors with CPU-pinned all-MiniLM-L6-v2 and upserts to
  ChromaDB.
- Builds and persists a per-document rank_bm25 (BM25Okapi) index over the exact
  same sanitized chunks.
"""

from __future__ import annotations

import gc
import hashlib
import logging
import pickle
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chromadb
import pymupdf
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

import config

logger = logging.getLogger("datadoc.ingestion")

# Decode /GXX hex glyph artifacts (e.g. /G63 -> 'c') for printable ASCII 0x20..0x7E.
_GLYPH_HEX_RE = re.compile(r"/G([0-9A-Fa-f]{2})")
# Join soft-hyphenated words split across line breaks (e.g. unautho-\nrized -> unauthorized).
_HYPHEN_LINEBREAK_RE = re.compile(r"([A-Za-z])-\r?\n[ \t]*([a-z])")
# Collapse horizontal whitespace runs while preserving single spaces and line structure.
_HORIZONTAL_SPACE_RE = re.compile(r"[ \t\f\v]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")

# Normalize thousands commas inside numbers (e.g. 1,250.50 -> 1250.50) before tokenizing.
_THOUSANDS_COMMA_RE = re.compile(r"(?<=\d),(?=\d{3}\b)")
# Preserve alphanumeric tokens, decimals, SKUs, acronyms, and section refs like 4.2(b).
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[._-][a-z0-9]+)*(?:\([a-z0-9]+\))*")

_embedding_model_singleton: SentenceTransformer | None = None


def _decode_glyph_match(match: re.Match[str]) -> str:
    code = int(match.group(1), 16)
    if 0x20 <= code <= 0x7E:
        return chr(code)
    return match.group(0)


def sanitize_extracted_text(text: str) -> str:
    """
    Clean PyMuPDF-extracted page text before chunking and indexing.

    - Decodes /GXX hex glyph artifacts (printable ASCII 0x20-0x7E).
    - Joins hyphenated line breaks (unautho-\\nrized -> unauthorized).
    - Collapses redundant spaces/blank lines without altering numbers,
      equations, SKUs, or section references like 4.2(b).
    """
    if not text:
        return ""

    cleaned = text.replace("\r\n", "\n").replace("\r", "\n").replace("\u00a0", " ")
    cleaned = _GLYPH_HEX_RE.sub(_decode_glyph_match, cleaned)
    cleaned = _HYPHEN_LINEBREAK_RE.sub(r"\1\2", cleaned)
    cleaned = _HORIZONTAL_SPACE_RE.sub(" ", cleaned)
    cleaned = "\n".join(line.strip() for line in cleaned.split("\n"))
    cleaned = _MULTI_NEWLINE_RE.sub("\n\n", cleaned)
    return cleaned.strip()


def tokenize_for_bm25(text: str) -> list[str]:
    """
    Lightweight lowercased regex alphanumeric tokenizer.

    Preserves numbers, decimal figures (3.14), SKUs (sku-104a), acronyms (ebitda),
    and section references such as 4.2(b) or 3.1(a)(ii).
    """
    if not text:
        return []
    normalized = _THOUSANDS_COMMA_RE.sub("", text.lower())
    return _TOKEN_RE.findall(normalized)


def get_embedding_model(
    model_name: str = config.EMBEDDING_MODEL_NAME,
    device: str = config.MODEL_DEVICE,
) -> SentenceTransformer:
    """Return a lazy-loaded, CPU-pinned SentenceTransformer singleton."""
    global _embedding_model_singleton
    if _embedding_model_singleton is None:
        _embedding_model_singleton = SentenceTransformer(model_name, device=device)
    return _embedding_model_singleton


def compute_file_sha256(file_path: str | Path, chunk_bytes: int = 1024 * 1024) -> str:
    """Stream-hash a file in 1 MB blocks without loading it fully into memory."""
    hasher = hashlib.sha256()
    with open(file_path, "rb") as fh:
        while block := fh.read(chunk_bytes):
            hasher.update(block)
    return hasher.hexdigest()


def make_chunk_id(
    doc_id: str,
    page_number: int,
    page_chunk_index: int,
    text: str,
    parser_version: str = config.PARSER_VERSION,
) -> str:
    """Generate a unique, deterministic, parser-versioned chunk identifier."""
    digest = hashlib.sha256(
        f"{parser_version}|{doc_id}|{page_number}|{page_chunk_index}|{text}".encode("utf-8")
    ).hexdigest()[:12]
    return f"{doc_id[:12]}_p{page_number}_c{page_chunk_index}_{digest}"


@dataclass(slots=True)
class DocumentChunk:
    """Lightweight representation of a single indexed PDF chunk."""

    chunk_id: str
    doc_id: str
    source_file: str
    page_number: int
    text: str
    parser_version: str = config.PARSER_VERSION

    def to_metadata(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "source_file": self.source_file,
            "page_number": self.page_number,
            "parser_version": self.parser_version,
        }


class BM25DocumentIndex:
    """Per-document BM25Okapi sparse index paired with its chunk payloads."""

    def __init__(
        self,
        doc_id: str,
        chunks: list[DocumentChunk],
        parser_version: str = config.PARSER_VERSION,
    ) -> None:
        self.doc_id = doc_id
        self.parser_version = parser_version
        self.chunks = chunks
        tokenized_corpus = [tokenize_for_bm25(chunk.text) for chunk in chunks]
        self._bm25: BM25Okapi | None = (
            BM25Okapi(tokenized_corpus) if tokenized_corpus else None
        )
        # BM25Okapi assigns idf <= 0 to tokens when corpus_size <= 2.
        if self._bm25 is not None and self._bm25.corpus_size <= 2:
            self._bm25.idf = {
                tok: (val if val > 0.0 else 0.5)
                for tok, val in self._bm25.idf.items()
            }

    @property
    def chunk_count(self) -> int:
        return len(self.chunks)

    def search(
        self,
        query: str,
        top_k: int = config.HYBRID_CANDIDATE_TOP_K,
    ) -> list[tuple[DocumentChunk, float]]:
        """Return top-k positive-scoring chunks sorted descending by BM25 score."""
        if not self._bm25 or not self.chunks or top_k <= 0:
            return []

        query_tokens = tokenize_for_bm25(query)
        if not query_tokens:
            return []

        scores = self._bm25.get_scores(query_tokens)
        scored = [
            (idx, float(score))
            for idx, score in enumerate(scores)
            if score > 0.0
        ]
        scored.sort(key=lambda item: item[1], reverse=True)
        return [(self.chunks[idx], score) for idx, score in scored[:top_k]]

    @staticmethod
    def index_filename(
        doc_id: str,
        parser_version: str = config.PARSER_VERSION,
    ) -> str:
        return f"{doc_id}_{parser_version}.pkl"

    def save(self, bm25_dir: str | Path = config.BM25_INDEX_DIR) -> Path:
        """Persist the parser-versioned per-document BM25 index to disk."""
        target_dir = Path(bm25_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        path = target_dir / self.index_filename(self.doc_id, self.parser_version)
        with open(path, "wb") as fh:
            pickle.dump(self, fh, protocol=pickle.HIGHEST_PROTOCOL)
        return path

    @classmethod
    def load(
        cls,
        doc_id: str,
        bm25_dir: str | Path = config.BM25_INDEX_DIR,
        parser_version: str = config.PARSER_VERSION,
    ) -> BM25DocumentIndex:
        """Load a previously persisted parser-versioned per-document BM25 index."""
        path = Path(bm25_dir) / cls.index_filename(doc_id, parser_version)
        if not path.exists():
            raise FileNotFoundError(
                f"BM25 index not found for doc_id={doc_id} parser_version={parser_version} at {path}"
            )
        with open(path, "rb") as fh:
            loaded = pickle.load(fh)
        if not isinstance(loaded, cls):
            raise TypeError(f"Invalid BM25 index object at {path}")
        if getattr(loaded, "parser_version", None) != parser_version:
            raise FileNotFoundError(
                f"Stale BM25 index parser_version={getattr(loaded, 'parser_version', None)} != {parser_version}"
            )
        return loaded


@dataclass
class IngestionResult:
    """Summary and index handles produced by ingest_pdf()."""

    doc_id: str
    source_file: str
    page_count: int
    chunk_count: int
    preview_page: int
    preview_text: str
    bm25_index: BM25DocumentIndex
    collection_name: str
    parser_version: str = config.PARSER_VERSION
    skipped_reembed: bool = False


def get_chroma_collection(
    persist_path: str | Path = config.CHROMA_DB_PATH,
    collection_name: str = config.CHROMA_COLLECTION_NAME,
) -> chromadb.Collection:
    """Return or create the persistent cosine-space ChromaDB collection."""
    Path(persist_path).mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(persist_path))
    return client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )


def extract_and_chunk_pdf(
    pdf_path: str | Path,
    doc_id: str,
    source_file: str,
    chunk_size: int = config.CHUNK_SIZE,
    chunk_overlap: int = config.CHUNK_OVERLAP,
    parser_version: str = config.PARSER_VERSION,
) -> tuple[int, list[DocumentChunk]]:
    """
    Stream PDF pages via PyMuPDF (fitz), sanitize text, and split into chunks.

    Returns (total_readable_pages, list_of_DocumentChunk).
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks: list[DocumentChunk] = []
    readable_pages = 0

    with pymupdf.open(str(pdf_path)) as doc:
        for zero_based_page, page in enumerate(doc):
            page_number = zero_based_page + 1  # 1-indexed page number
            raw_text = page.get_text("text") or ""
            sanitized_text = sanitize_extracted_text(raw_text)
            if not sanitized_text:
                continue

            readable_pages += 1
            split_texts = splitter.split_text(sanitized_text)
            for page_chunk_idx, chunk_text in enumerate(split_texts):
                cleaned = chunk_text.strip()
                if not cleaned:
                    continue
                chunk_id = make_chunk_id(
                    doc_id=doc_id,
                    page_number=page_number,
                    page_chunk_index=page_chunk_idx,
                    text=cleaned,
                    parser_version=parser_version,
                )
                chunks.append(
                    DocumentChunk(
                        chunk_id=chunk_id,
                        doc_id=doc_id,
                        source_file=source_file,
                        page_number=page_number,
                        text=cleaned,
                        parser_version=parser_version,
                    )
                )

    return readable_pages, chunks


def _get_existing_current_chunk_count(
    collection: chromadb.Collection,
    doc_id: str,
    parser_version: str,
) -> int:
    """Count chunks stored in ChromaDB for doc_id matching the active parser_version."""
    try:
        existing = collection.get(
            where={
                "$and": [
                    {"doc_id": doc_id},
                    {"parser_version": parser_version},
                ]
            },
            include=[],
        )
        return len(existing.get("ids") or [])
    except Exception:
        return 0


def _purge_doc_chunks(collection: chromadb.Collection, doc_id: str) -> None:
    """Remove any stale chunks for doc_id before re-indexing."""
    try:
        collection.delete(where={"doc_id": doc_id})
    except Exception:
        pass


def ingest_pdf(
    pdf_path: str | Path,
    doc_id: str | None = None,
    source_file: str | None = None,
    collection: chromadb.Collection | None = None,
    embedding_model: SentenceTransformer | None = None,
    persist_path: str | Path = config.CHROMA_DB_PATH,
    collection_name: str = config.CHROMA_COLLECTION_NAME,
    bm25_dir: str | Path | None = config.BM25_INDEX_DIR,
    chunk_size: int = config.CHUNK_SIZE,
    chunk_overlap: int = config.CHUNK_OVERLAP,
    batch_size: int = config.EMBEDDING_BATCH_SIZE,
    parser_version: str = config.PARSER_VERSION,
    force_reindex: bool = False,
) -> IngestionResult:
    """
    Parse via PyMuPDF, sanitize, chunk, batch-embed into ChromaDB, and build BM25.

    Automatically re-indexes if existing ChromaDB entries lack the current parser_version.
    """
    path = Path(pdf_path)
    resolved_doc_id = doc_id or compute_file_sha256(path)
    resolved_source_file = source_file or path.name

    page_count, chunks = extract_and_chunk_pdf(
        pdf_path=path,
        doc_id=resolved_doc_id,
        source_file=resolved_source_file,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        parser_version=parser_version,
    )

    if page_count == 0 or not chunks:
        raise ValueError(
            f"No readable text could be extracted from '{resolved_source_file}'."
        )

    bm25_index = BM25DocumentIndex(
        doc_id=resolved_doc_id,
        chunks=chunks,
        parser_version=parser_version,
    )
    if bm25_dir is not None:
        bm25_index.save(bm25_dir)

    target_collection = collection or get_chroma_collection(
        persist_path=persist_path,
        collection_name=collection_name,
    )

    existing_current_count = (
        0
        if force_reindex
        else _get_existing_current_chunk_count(
            target_collection,
            resolved_doc_id,
            parser_version,
        )
    )
    skipped_reembed = existing_current_count == len(chunks)

    if not skipped_reembed:
        _purge_doc_chunks(target_collection, resolved_doc_id)
        model = embedding_model or get_embedding_model()
        logger.info(
            "Indexing document | doc_id=%s parser=%s source_file=%s pages=%d chunks=%d",
            resolved_doc_id,
            parser_version,
            resolved_source_file,
            page_count,
            len(chunks),
        )
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            batch_texts = [item.text for item in batch]
            vectors = model.encode(
                batch_texts,
                batch_size=min(32, len(batch_texts)),
                show_progress_bar=False,
                convert_to_numpy=True,
            )
            target_collection.upsert(
                ids=[item.chunk_id for item in batch],
                documents=batch_texts,
                embeddings=vectors.tolist(),
                metadatas=[item.to_metadata() for item in batch],
            )
            del vectors
    else:
        logger.info(
            "Reusing current ChromaDB index | doc_id=%s parser=%s chunks=%d",
            resolved_doc_id,
            parser_version,
            len(chunks),
        )

    first_chunk = chunks[0]
    if len(chunks) > 200:
        gc.collect()

    return IngestionResult(
        doc_id=resolved_doc_id,
        source_file=resolved_source_file,
        page_count=page_count,
        chunk_count=len(chunks),
        preview_page=first_chunk.page_number,
        preview_text=first_chunk.text,
        bm25_index=bm25_index,
        collection_name=target_collection.name,
        parser_version=parser_version,
        skipped_reembed=skipped_reembed,
    )
