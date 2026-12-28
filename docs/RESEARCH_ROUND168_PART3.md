# Research Round 168 Part 3 — Randomized-Order 1,000-Query Paired FP32 vs Tiled INT8 (`#7`)

**Review commit addressed:** `69f574c` (High item #7 — eliminate fixed-order bias)
**Base commit:** `9f831fc75e2c2f392b4d98513c390a53cd6c2232`
**Embeddings:** cached real FiQA+TREC-COVID MiniLM (`50,000 × 384`, `1,000` queries)

## Results — `research_round168_part3.py` (`runs_v3/research_round168_part3/results.json`)
- **Randomization:** `fp32_first=488/1000`.
- **Exact ordered top-10 agreement:** `1000/1000` (`mean_rerank_candidates=16.04`).
- **FP32 (`p50/p95/p99`):** `3.683 / 4.239 / 4.592 ms`.
- **Tiled NumPy INT8 (`p50/p95/p99`):** `22.907 / 29.89 / 32.151 ms`.
- **Paired bootstrap 95% p99 diff CI (`INT8 − FP32`):** `[26.778, 28.275] ms`.
