# Research Round 122 (Part 2) — Mixed Contention, Actual-Probe Null Risk, Streamed INT4 Peak Memory, and Shadow Replay Parity

Completes remaining High items (**#5, #6, #8, #9**) from review commit `309b15f537762c2d8152ea523a85dd3806c58bd0` against parent `fcddedbdc9d5684e16b7d8ec702a6eb234b0bd02`.

## Summary

- **Script:** `research_round122_part2.py` (`OPENBLAS_NUM_THREADS=2`, `6.95s`).
- **Artifact:** `runs_v3/research_round122_part2/results.json` (`SHA-256: 939a12263f99e4e0d308a359bbcf85782ac7c510ed42eabe514baf31bd331652`).

## #5 · High · Mixed shared/disjoint contention (10 rounds × 16 OS workers)

8 disjoint workers (rows `1..8`) + 8 competing hot-row workers (row `0`, revisions `1..8`):

- `ok_rounds`: **`10 / 10`**
- `total_errors`: **`0`**
- Every round preserved all 8 disjoint rows and strictly monotone hot-row revisions.

## #6 · High · Actual-probe cumulative null risk (1,000 sessions × 10 steps)

Called `verify_probe_only_interval_bound` directly with `tight_bound=True, two_sided_bound=True` under ledger `α_j = 0.05 / (j(j+1))`:

- `false_sessions`: **`26 / 1,000`** (`0.0260`)
- `one_sided_95_upper`: **`0.0356`** (`<= 0.05`: **`True`**)
- `defer_calls`: **`1`**

## #8 · High · Streamed packed INT4 peak working memory (`N = 100,000, d = 384`, chunk `4,096`)

- `packed_int4_bytes`: **`19,400,000 B`**
- `streamed_peak_traced_bytes` (via `tracemalloc`, never allocating full decoded FP32 matrix): **`20.8 MB`** vs **`153.6 MB`** FP32 equivalent (**86.5% lower peak memory**, **7.4×** reduction)
- `streamed_batch_ms` (16 queries): **`70.2 ms`**

## #9 · High · Uninterrupted vs interrupted shadow stream parity

- `exact_parity`: **`True`**
- `version`: **`3`**
- `log`: **`[(1, 0, 1), (2, 0, 2), (3, 1, 1)]`**
