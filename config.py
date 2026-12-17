"""
Configuration Module for DataDoc.

Stores application-wide constants, model identifiers, chunking/retrieval
hyperparameters, parser version tags, and local storage paths.
"""

APP_NAME = "DataDoc"
APP_TITLE = "DataDoc — Document Intelligence & Hybrid RAG Copilot"
APP_VERSION = "2.1"

# Bump this tag whenever PDF extraction/sanitization changes to invalidate stale indexes.
PARSER_VERSION = "v2_pymupdf_clean"

# Embedding & Reranking Models (CPU-pinned for Streamlit Community Cloud ~1 GB RAM limit)
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
RERANKER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
MODEL_DEVICE = "cpu"

# Chunking Configuration
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
EMBEDDING_BATCH_SIZE = 64

# Retrieval & Fusion Configuration
RRF_K = 60
DENSE_ONLY_TOP_K = 5
HYBRID_CANDIDATE_TOP_K = 20
RERANK_CANDIDATE_TOP_K = 10
FINAL_TOP_K = 5

# LLM Router Defaults
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"
DEFAULT_OLLAMA_MODEL = "llama3.2"
LLM_TIMEOUT_SECONDS = 12.0

# Storage Paths
CHROMA_DB_PATH = "data/chroma_db"
CHROMA_COLLECTION_NAME = "datadoc_chunks"
BM25_INDEX_DIR = "data/bm25"
UPLOAD_DIR = "data/uploads"
