# DataDoc RAG Benchmark Summary

- **Generated (UTC):** 2026-12-17 17:45:42 UTC
- **PDF Evaluated:** `LINEAR_CONTROL_SYSTEMS_with_MATLAB_Appli.pdf` (694 pages, 1449 chunks)
- **Eval Set:** `eval/sample_questions.json` (35 questions: 28 answerable, 7 unanswerable)
- **Judge Provider:** `groq`

| Metric | Dense Only (Baseline) | Hybrid + Rerank | Delta (Hybrid - Dense) |
|---|---:|---:|---:|
| Faithfulness (LLM Judge) | 0.6973 (22/28) | 0.7304 (24/28) | +0.0331 |
| Answer Correctness (LLM Judge) | 0.7614 (22/28) | 0.7583 (24/28) | -0.0031 |
| Page Hit@1 (Overall) | 0.7143 | 0.8571 | +0.1428 |
| Page Hit@1 (Exact Lookup) | 0.5000 | 0.7143 | +0.2143 |
| Page Hit@1 (Multi-Page) | 0.9286 | 1.0000 | +0.0714 |
| Page Hit@3 (Overall) | 0.8214 | 0.8929 | +0.0715 |
| Page Hit@5 (Overall) | 0.9286 | 0.9286 | +0.0000 |
| MRR@5 (Overall) | 0.7827 | 0.8780 | +0.0953 |
| MRR@5 (Exact Lookup) | 0.6190 | 0.7560 | +0.1370 |
| MRR@5 (Multi-Page) | 0.9464 | 1.0000 | +0.0536 |
| Unanswerable Refusal Accuracy | 1.0000 | 1.0000 | +0.0000 |
| Retrieval Latency (p50 / p95) | 48.8 / 90.5 ms | 74.5 / 107.0 ms | +25.7 ms (p50) |
| Rerank Latency (p50 / p95) | 0.0 / 0.0 ms | 752.0 / 1025.0 ms | +752.0 ms (p50) |
| Total Latency (p50 / p95) | 3137.8 / 5773.3 ms | 3979.8 / 6910.1 ms | +842.0 ms (p50) |
