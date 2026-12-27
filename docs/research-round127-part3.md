# Research Round 127 (Part 3) — Held-Out Cost Selector, FP32 Memmap Reranking, and 2k Drifting-Correlation Null Sweep

Extends Round 127 items **#4, #5, #6** from review commit `31fbbe3e7a6d5211d15f046d879fe9f8629c1526` against parent `5319e72d035ddefd9420c9427c120c130282623a`.

## Summary

- **Script:** `research_round127_part3.py` (`OPENBLAS_NUM_THREADS=2`, `5.81s`, `script_sha256`: `df501b3e7d3fe845a91faccd4df0f452c2f91456939386d143aa12b1a3525683`).
- **Artifact:** `runs_v3/research_round127_part3/results.json` (`SHA-256: 0e5a2dac96e1e4c008c3283082e5f599e4bdd8034bd08afe478da765fdcca3a1`, `MANIFEST.sha256`: `results.json: OK`).

## #6 · High · Held-out learned cost selector on contiguous packed geometric indexing

Ridge linear model fitted on `18` training workloads (`N ∈ {4096, 8192, 16384}`, `r ∈ {0.35, 0.45, 0.55, 0.65, 0.75, 0.85}`, `d = 384, k = 32, n_q = 64`) predicting `(blas_ms - packed_ms)` from `[1, est_row_skip, log2(N/4096)]`, evaluated on `18` fresh held-out seeds:

- **Selector accuracy:** **`15 / 18`** (`83.33%`)
- **Exact winner ID agreement:** **`100%`**
- **Held-out `p95` latency:**
  - `always_packed`: `19.39 ms`
  - `always_blas`: **`5.88 ms`**
  - **`routed`:** **`5.88 ms`**
  - `oracle`: **`5.88 ms`**
- `beats_or_ties_faster_fixed`: **`True`**

## #5 · High · FP32 `memmap` reranking (`N = 100,000, d = 384`, `250` queries)

| Policy | FP32 agreement | Expanded | `p50` (ms) | `p95` (ms) |
|---|---:|---:|---:|---:|
| Fixed `@16` | **`250 / 250`** | — | `0.0175` | `0.0567` |
| Fixed `@32` | **`250 / 250`** | — | `0.0185` | `0.0583` |
| Adaptive `16 → 32` | **`250 / 250`** | `204` | `0.0050` | `0.0075` |

*Measurement caveat:* `@16`, `@32`, and `adapt16 → 32` ran sequentially on the same `memmap` file per query, so the OS page cache was already warm for `adapt16 → 32`; treat `@16` (`0.0567 ms`) and `@32` (`0.0583 ms`) as the first-touch bounds.

## #4 · Critical · 2,000-session drifting-correlation null sweep (`ρ ∈ {0.0, 0.25, 0.75}`)

- `false_sessions`: **`9 / 2,000`** (`0.0045`)
- `one_sided_95_upper`: **`0.0077`** (`<= 0.05`: **`True`**)
- `defers`: **`0`**
- `rank_transition_durable_defer_ok` (`(16, 2e-10)` through `RiskBudgetLedger` + `DecisionStore`): **`True`** (`defer`, `state=None`)
