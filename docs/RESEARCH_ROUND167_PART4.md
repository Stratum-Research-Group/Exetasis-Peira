# Research Round 167 Part 4 — 1,000-Query Paired FP32 vs Tiled INT8 + Bounded Rerank (`#6`)

**Review commit addressed:** `adec0fc` (High item #6 — paired latency intervals & exact agreement)
**Base commit:** `9f77df17d198b08ca346d745ec2162237325bb47`
**Embeddings:** cached real FiQA+TREC-COVID MiniLM (`50,000 × 384`, `1,000` queries)

## Results — `research_round167_part4.py` (`runs_v3/research_round167_part4/results.json`)
- **Exact ordered top-10 agreement:** **`1000/1000`** (`mean_rerank_candidates=16.04` out of `50,000`).
- **FP32 (`p50/p95/p99`):** `3.828 / 4.249 / 4.62 ms`.
- **Tiled NumPy INT8 (`p50/p95/p99`):** `24.523 / 31.467 / 33.652 ms`.
- **Paired bootstrap 95% p99 diff CI (`INT8 − FP32`):** `[28.528, 30.472] ms` (uncapped RAM; confirms fused SIMD kernel is required to avoid NumPy upcast cost).
