# Research Round 125 (Part 2) — Adaptive 100k INT4 Reranking, Fine Crossover Sweep, and Complete Row-by-Row Lifecycle Parity

Completes remaining Round 125 High items (**#5, #6, #7**) from review commit `72c648fa1830dde847a90f35bf9f6ed8b75b9527` against parent `57e65295ac59e0b2041498fc780243ca741df73e`.

## Summary

- **Script:** `research_round125_part2.py` (`OPENBLAS_NUM_THREADS=2`, `9.12s`).
- **Artifact:** `runs_v3/research_round125_part2/results.json` (`SHA-256: 34e8375046e2adfac80d7ccf7f5d5c764591005949d2d121e6e77e31cf7c8ff9`).

## #5 · High · Fixed vs adaptive INT4 shortlist reranking (`N = 100,000, d = 384`, 200 queries)

| Policy | FP32 top-1 agreement | Notes |
|---|---:|---|
| Fixed `@8` | `199 / 200` | — |
| Fixed `@16` | **`200 / 200`** | Recommended baseline |
| Fixed `@32` | **`200 / 200`** | — |
| Adaptive `8 → 32` (`gap < 0.05`) | **`200 / 200`** | Expanded `185 / 200`, `1.40 ms` |

## #6 · High · Fine equal-time crossover sweep (`0.700–0.790`, step `0.005`, 12 seeds, paired bootstrap)

The local equal-time crossover `(online_ms - blas_ms = 0)` sits sharply between **`0.735`** (`-0.12 ms`) and **`0.740`** (`+0.41 ms`), rising to `+0.81 ms` at `0.745`. Full per-step 95% bootstrap intervals are stored in `results.json`.

## #7 · High · Complete row-by-row lifecycle parity (`102` writes)

Uninterrupted vs interrupted (crash post-`mem.json` on `f0:v1`, overtaking `f0:v2`, then 100 writes `w2..w101`):

- `index_all_rows_equal`: **`True`**
- `memory_all_rows_equal`: **`True`**
- `journal_all_records_equal`: **`True`**
- `version_equal`: **`True`** (`version = 102`)
