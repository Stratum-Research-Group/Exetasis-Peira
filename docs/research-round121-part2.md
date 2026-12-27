# Research Round 121 (Part 2) — Backoff Lock, 10k Null Risk, 100k Retrieval Economics, Sparse Forecasting, and Lifecycle Replay

Completes remaining Round 121 items (**#3, #5, #7, #8, #9, #10**) from review commit `c3633da44969ae5ec54539b9d65a3c21f1624cb` against parent `642b74a4b93648a9fc69262c420a96f8d4754d18`.

## Summary

- **Code change (`manifold_v2.py`):** Updated `_cross_process_file_lock` to use non-blocking `msvcrt.LK_NBLCK` / `fcntl.LOCK_NB` with bounded exponential-jitter backoff (`timeout_s = 30.0`), preventing Windows `Errno 36` deadlock under 32-worker contention.
- **Unit tests:** `55/55 OK` (`test_manifold_v1.py` + `test_manifold_v2.py`, run with `OPENBLAS_NUM_THREADS=2`).
- **Script:** `research_round121_part2.py` (`OPENBLAS_NUM_THREADS=2`, `5.74s`).
- **Artifact:** `runs_v3/research_round121_part2/results.json` (`SHA-256: 3b6b521cb8e8269d6b13e9568826cfe2fbd7c21087bd16a07a7aa2c5792c8bfa`).

## #3 · Critical · Bounded-backoff 32-worker contention (3 rounds)

| Round | Errors | Index version | Journal rows | Wall ms | Worker p99 ms |
|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 32 | 32 | 1,275.3 | 888.1 |
| 1 | 0 | 32 | 32 | 1,200.4 | 656.7 |
| 2 | 0 | 32 | 32 | 1,182.9 | 764.4 |

## #5 · High · Cumulative statistical write risk (10,000 null sessions × 20 steps)

- `sessions_with_false_write`: **`446 / 10,000`** (`0.0446`)
- `one_sided_95_upper`: **`0.0481`** (`<= 0.05`: **`True`**)

## #7 · High · 100,000-vector retrieval economics (`N = 100,000, d = 384`, 20 queries)

- `FP32`: `153,600,000 B`, BLAS `16.9 ms`
- `INT4`: `19,400,000 B` (**87.4% smaller**) + `FP32` directional side data `800,000 B`
- `dir_agree`: **`20/20 (100%)`**, `mean_checks`: **`3,308.6 / 100,000` (`3.3%`)**, scalar rerank batch: `157.7 ms`

## #8 · High · External SciFact / NFCorpus validation

`unavailable_offline` — `datasets` package and corpora are not cached in this offline environment.

## #9 · High · Sparse forecasting (`audit_rate = 0.10`, hidden reset `t = 600`)

- `hot_slow`: `decay = 0.1531` vs `hedge = 0.1835`
- `rare_fast`: `neutral = 0.2500` vs `decay = 0.3684`

## #10 · High · End-to-end lifecycle shadow replay

Combined crash post-`mem.json` (`f0:v1`), overtaking `f0:v2` (must drain `v1` first), stale `f0:v1b` rejection, and resumable deferred `f1:v1` (`max_evals = 1 → 1000`):

- `f0_index = 0.51`, `f1_index = 0.30`, `journal_records = 3`, `stale_decision = stale_rejected`, `defer_transition = ['defer', 'accept']`, **`ok = True`**.
