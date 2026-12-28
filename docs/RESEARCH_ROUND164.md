# Research Round 164 — Selector Under Drift, Calibrated Signed-Score Restoration & Matched Batch/Tail-Latency Checks

**Review commit addressed:** `a3c606c` (High items #6, #7, #8)
**Base commit:** `f8f5eb7ee5df237c5905662d329184aef5dfab43`
**Embeddings:** cached real FiQA+TREC-COVID MiniLM (`real_100k_fiqa_tcov_minilm.npz`)

## Results — `research_round164.py` (`runs_v3/research_round164/results.json`)
- **#6 Selector under drift (`20k` docs, `2×250` real query phases):**
  - `fixed_int8_total_ms=663.18 ms`, `frozen_selector_total_ms=721.78 ms` (`+58.6 ms` selector overhead).
  - Raw exact top-10 agreement (pre-rerank): `INT8=73.2%`, `INT4=2.4%`.
  - Recommendation: **keep `fixed_int8`**.
- **#7 Calibrated signed-score restoration (`4k` real normalized MiniLM vectors, `100` calib / `100` held-out):**
  - Selected additive penalty `c=0.12`.
  - Held-out: `retained_recall=1.0`, `restored_recall=1.0`, `retention_loss=0.0` (within 1% budget).
- **#8 Matched batch & held-out slowest-decile predictor (`25k` docs, exact ordered top-10 verified on every batch):**
  - `B=6`: GEMM `4.416 ms` vs per-query `9.128 ms`
  - `B=8`: GEMM `4.345 ms` vs per-query `11.202 ms`
  - `B=10`: GEMM `5.780 ms` vs per-query `15.514 ms`
  - `B=12`: GEMM `5.901 ms` vs per-query `17.561 ms`
  - Held-out frozen score-gap slowest-decile predictor: `fnr=0.8696` (negative result — keep latency routing off).
