# DataDoc — Document Intelligence & Hybrid RAG Copilot

Dense vector search alone struggles on technical PDFs containing exact section references (`4.2(b)`), SKUs, decimals, and typeset extraction artifacts, while ungrounded LLMs risk fabricating answers when facts are missing. **DataDoc** combines PyMuPDF extraction with `/GXX` hex-glyph sanitization, BM25 + ChromaDB hybrid retrieval fused via Reciprocal Rank Fusion (`k=60`), CPU Cross-Encoder reranking, and a multi-provider fallback router (`Gemini → Groq → Ollama`) enforcing `[Page X]` citations and strict refusal. Designed to stay lightweight and memory-safe for Streamlit Community Cloud (`~1 GB` RAM) on multi-hundred-page PDFs.

**Live Streamlit App:** https://datadoc-ai-copilot.streamlit.app

---

## System Architecture

```mermaid
flowchart LR
    PDF["PDF Upload (60MB+ / 600+ pages)"] --> PARSE["PyMuPDF + Hex Glyph Sanitizer"]
    PARSE --> CHUNK["LangChain Chunker (1000 / 150 overlap)"]
    CHUNK --> DENSE["ChromaDB (all-MiniLM-L6-v2, CPU)"]
    CHUNK --> BM25["BM25Okapi (Alphanumeric Tokenizer)"]
    DENSE -->|"Top-20 Dense"| RRF["Reciprocal Rank Fusion (k=60)"]
    BM25 -->|"Top-20 Sparse"| RRF
    RRF -->|"Top-10 Fused"| RERANK["Cross-Encoder Reranker (ms-marco-MiniLM-L-6-v2, CPU)"]
    RERANK -->|"Top-5 Chunks"| ROUTER["LLM Router: Gemini -> Groq -> Ollama"]
    ROUTER --> ANSWER["Grounded Answer + Inline [Page X] Citations / Strict Refusal"]
```

### Core Modules
- `src/ingestion.py` — Streaming PyMuPDF page extraction, `/GXX` hex glyph decoding, hyphenated line-break repair, deterministic `chunk_id` generation (`chunk_id`, `doc_id`, `source_file`, `page_number`, `parser_version`), batched ChromaDB upsert, and per-document `BM25Okapi` index persistence.
- `src/retriever.py` — Configurable `"dense"` (top-5 baseline) and `"hybrid"` (`top-20` dense + `top-20` BM25 → RRF `k=60` → `top-10` CPU Cross-Encoder reranked to `top-5`) pipeline with per-stage latency tracking (`retrieval_ms`, `rerank_ms`, `llm_ms`, `total_ms`).
- `src/prompts.py` — Strict document-grounded system prompt requiring inline `[Page X]` citations and exact refusal (`"Not found in the uploaded document."`) when context is insufficient.
- `src/router.py` — `Gemini → Groq → Ollama` fallback router with `12s` per-provider timeouts and structured Python `logging` of active provider, fallback trigger reasons, and latency.
- `app.py` — Memory-safe Streamlit UI using `@st.cache_resource` for models/indexes, streaming PDF hashing, sidebar retrieval mode toggle, provider badge, per-stage latency metrics, **View Sources**, and **Router Diagnostics**.

---

## Benchmark & Ablation Results

Evaluated offline with `eval/run_ragas_eval.py` comparing **Dense Only (Baseline)** against **Hybrid + Rerank** on the exact same ingested chunks:

| Metric | Dense Only (Baseline) | Hybrid + Rerank | Delta (Hybrid - Dense) |
|---|---:|---:|---:|
| Context Recall | `[TBD — run eval/run_ragas_eval.py]` | `[TBD — run eval/run_ragas_eval.py]` | `[TBD]` |
| Context Precision | `[TBD — run eval/run_ragas_eval.py]` | `[TBD — run eval/run_ragas_eval.py]` | `[TBD]` |
| Faithfulness | `[TBD — run eval/run_ragas_eval.py]` | `[TBD — run eval/run_ragas_eval.py]` | `[TBD]` |
| Answer Relevancy | `[TBD — run eval/run_ragas_eval.py]` | `[TBD — run eval/run_ragas_eval.py]` | `[TBD]` |
| Page Hit@5 Recall | `[TBD — run eval/run_ragas_eval.py]` | `[TBD — run eval/run_ragas_eval.py]` | `[TBD]` |
| Unanswerable Refusal Accuracy | `[TBD — run eval/run_ragas_eval.py]` | `[TBD — run eval/run_ragas_eval.py]` | `[TBD]` |
| Retrieval Latency (p50 / p95) | `[TBD — run eval/run_ragas_eval.py]` | `[TBD — run eval/run_ragas_eval.py]` | `[TBD]` |
| Rerank Latency (p50 / p95) | `[TBD — run eval/run_ragas_eval.py]` | `[TBD — run eval/run_ragas_eval.py]` | `[TBD]` |
| Total Latency (p50 / p95) | `[TBD — run eval/run_ragas_eval.py]` | `[TBD — run eval/run_ragas_eval.py]` | `[TBD]` |

---

## Local Setup

1. **Clone & create a virtual environment**
   ```bash
   git clone https://github.com/adityakumar45127/DataDoc.git
   cd DataDoc
   python -m venv venv
   # Windows: venv\Scripts\activate
   # Linux/macOS: source venv/bin/activate
   ```

2. **Install runtime dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure API keys** in `.env` at the project root (or Streamlit Secrets in cloud):
   ```env
   GOOGLE_API_KEY=your_google_gemini_api_key
   GROQ_API_KEY=your_groq_api_key
   ```
   Optional local Tier-3 fallback: install [Ollama](https://ollama.com/) and pull `llama3.2` (`ollama pull llama3.2`).

4. **Launch the Streamlit app**
   ```bash
   streamlit run app.py
   ```

---

## Verification & Testing

Run the offline unit and pipeline test suite:
```bash
pytest -v
```

---

## Running the RAGAS Benchmark

1. **Install evaluation-only dependencies** (kept separate from `requirements.txt` so Streamlit Cloud stays lean):
   ```bash
   pip install -r requirements-eval.txt
   ```

2. **Populate your Q&A evaluation dataset** in `eval/sample_questions.json` (or copy it to a custom JSON file with `"exact_lookup"`, `"multi_page"`, and `"unanswerable"` entries).

3. **Run a quick 3-question smoke test**:
   ```bash
   python eval/run_ragas_eval.py --pdf tests/sample.pdf --eval-set eval/sample_questions.json --limit 3 --delay 2.0
   ```

4. **Run the full benchmark** (writes `eval/results.json` and `eval/benchmark_summary.md`):
   ```bash
   python eval/run_ragas_eval.py --pdf path/to/your_document.pdf --eval-set eval/sample_questions.json --delay 2.0 --judge-provider gemini
   ```
   Use `--judge-provider groq` to judge with Groq, or `--skip-ragas` to measure deterministic `Page Hit@5`, refusal accuracy, and latency without judge LLM calls.
