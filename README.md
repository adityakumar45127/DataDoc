# DataDoc — Hybrid RAG Copilot for Large PDFs

DataDoc answers questions over multi-hundred-page technical PDFs using hybrid lexical + semantic search and CPU cross-encoder reranking, eliminating the missed exact lookups of dense-only RAG while staying within Streamlit Community Cloud's ~1 GB RAM limit. Every claim is grounded with inline `[Page X]` citations, and out-of-scope questions trigger strict refusal instead of hallucination.

**Live App:** https://datadoc-ai-copilot.streamlit.app

---

## Key Features

- **Clean PDF Extraction (`PyMuPDF`):** Streams 60MB+ / 600+ page PDFs page-by-page, decodes `/GXX` hex-glyph artifacts, and fixes hyphenated line breaks.
- **Hybrid Search (`BM25 + ChromaDB + RRF`):** Combines `all-MiniLM-L6-v2` dense vectors with a lowercased alphanumeric `BM25Okapi` index (preserving decimals, SKUs, and section IDs like `4.2(b)`) via Reciprocal Rank Fusion (`k=60`).
- **Cross-Encoder Reranking:** Reranks the top-10 fused candidates to top-5 on CPU (`ms-marco-MiniLM-L-6-v2`) to surface exact answers at Rank #1.
- **Inline `[Page X]` Citations & Strict Refusal:** Enforces page-level citations and responds `"Not found in the uploaded document."` when context is missing.
- **Multi-LLM Auto-Fallback:** Routes across `Gemini -> Groq (openai/gpt-oss-120b) -> Ollama` with `12s` timeouts and structured failure logging.

---

## How It Works

```mermaid
flowchart LR
    A[PDF] --> B[PyMuPDF]
    B --> C[ChromaDB]
    B --> D[BM25]
    C --> E[RRF Fusion]
    D --> E
    E --> F[Cross-Encoder Rerank]
    F --> G[Gemini / Groq / Ollama]
    G --> H[Cited Answer]
```

---

## Verified Benchmark Results

Evaluated on a 694-page engineering textbook PDF (`LINEAR_CONTROL_SYSTEMS_with_MATLAB_Appli.pdf`, 1,449 chunks) across 35 questions (14 exact lookup, 14 multi-page, 7 unanswerable), LLM-judged with Groq (`openai/gpt-oss-120b`):

| Metric | Dense Only | Hybrid + Rerank | Delta |
|---|---:|---:|---:|
| Page Hit@1 (Overall) | 71.4% | 85.7% | +14.3% |
| Page Hit@1 (Exact Lookup) | 50.0% | 71.4% | +21.4% |
| MRR@5 (Overall) | 0.783 | 0.878 | +0.095 |
| Faithfulness (LLM Judge) | 0.697 (22/28) | 0.730 (24/28) | +0.033 |
| Unanswerable Refusal Accuracy | 100% (7/7) | 100% (7/7) | Zero Hallucination |
| End-to-End Latency (p50) | 3.14 s | 3.98 s | +0.84 s |

- **Key takeaway:** Hybrid + Rerank places the exact right page at Rank #1 far more often (`+21.4%` on exact lookups, `+14.3%` overall) for only `+0.84 s` median latency overhead.
- **Grounding:** Both modes achieve `100% (7/7)` refusal accuracy on out-of-scope questions; see [`eval/benchmark_summary.md`](eval/benchmark_summary.md) for full metrics including `Hit@3`, `Hit@5`, `Answer Correctness`, and `p95` latency.

---

## Quick Start

1. **Install & run the Streamlit app** (add `GEMINI_API_KEY` and `GROQ_API_KEY` to `.env`):
   ```bash
   pip install -r requirements.txt
   streamlit run app.py
   ```

2. **Run the unit & pipeline test suite:**
   ```bash
   pytest -v
   ```

3. **Run the offline evaluation pipeline:**
   ```bash
   pip install -r requirements-eval.txt
   python eval/run_ragas_eval.py --pdf LINEAR_CONTROL_SYSTEMS_with_MATLAB_Appli.pdf --eval-set eval/sample_questions.json
   ```
