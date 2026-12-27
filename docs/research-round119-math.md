# Research Round 119 (Part 2) — Mathematical Verification (#6–#10)

Addresses High-priority mathematical verification items **#6–#10** from review commit `2b5c73e54792daf43de787e667e5971d8edbaf9f` against parent `9e586af75a643badf3cc471a5a52b48c4b5061d9`.

## Summary

- **Script:** `research_round119_math.py` (`OPENBLAS_NUM_THREADS=2`, `1.82s`).
- **Artifact:** `runs_v3/research_round119_math/results.json` (`SHA-256: 46307da005d4f15d138ad8fb8c9496f83e03669e6b51783b697cb753e5fc9482`).

## #6 · Deferred evidence management

- Identical retry of a capped reservation (`u_cap`) returns the same allocation (`j=1`), `no_double_spend_on_resume = True`.
- Adding fresh probes under a new update ID (`u_cap_fresh`) allocates a separate reservation (`j=2`, `α = 0.008333`).
- `total_reservations = 2`, `total_spent = 0.033333`.

## #7 · Resumable interval verification (sample 345)

| Chunk cap | Chunks | Sum new evals | Unique evals | Uninterrupted ref | Zero repeats | Matches ref |
|---:|---:|---:|---:|---:|---|---|
| 32 | 11 | 325 | 325 | 325 | `True` | `True` |
| 64 | 6 | 325 | 325 | 325 | `True` | `True` |
| 128 | 3 | 325 | 325 | 325 | `True` | `True` |

## #8 · Adaptive interval subdivision & pruning cost (10 seeds × 200 draws)

`disagreements_across_2000_draws = 0`.

| Strategy | Accepts | Defers | Total evals | p95 evals | Wall p50 (ms) |
|---|---:|---:|---:|---:|---:|
| `right_only` | 567 | 0 | 13,921 | 29.05 | 45.7 |
| **`two_sided_dfs`** | **567** | **0** | **13,468** | **28.00** | **44.2** |
| `two_sided_bestfirst` | 567 | 0 | 13,468 | 28.00 | 51.9 |

## #9 · Numerical stability boundaries

Near-dependent columns (`eps ∈ {1e-2, 1e-4, 1e-6, 1e-9}`): all 4 rejected cleanly in **1** evaluation with **0** false acceptances. Rescaling (`1e-6, 1.0, 1e6`) preserves decisions identically.

## #10 · Correlation model mismatch

Heterogeneous batch correlations `[0.0, 0.1, 0.5, 0.9, 0.2, 0.8, 0.3]`, unequal sizes `[1, 2, 4, 8, 16, 32, 64]`, 400 draws/cell:

| β | Accept / Reject / Defer | Rate | 95% Wilson CI |
|---:|---:|---:|---|
| 0.15 (null) | 21 / 379 / 0 | `0.0525` | `[0.0346, 0.0789]` |
| 0.25 (useful) | 294 / 106 / 0 | `0.7350` | `[0.6897, 0.7759]` |

## Remaining open Round 119 items

Items **#11–#18** (retrieval economics at 10k/100k, block pruning, finite-precision rounding, SciFact/NFCorpus transfer, competitive forecasting, phase recovery, sparse feedback, and integrated shadow run) remain open.
