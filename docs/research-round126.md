# Research Round 126 — Root-Interval Reconstruction, 10k Null-Session Validation, and Fixed Top-16 vs Adaptive Reranking

Addresses Critical items **#1–#4** and High item **#5** from review commit `70ec04d70e9c2f0ca232103686b970035b9caac` against parent `ee4d1f001346907d52a3ae85b52fa2b8f1a2c8ab`.

## Summary

- **Code fix (`manifold_v2.py`):** On any nonempty resumable `state`, `verify_probe_only_interval_bound` now reconstructs traversal from the original root interval `pending = [(rho_lo_f, rho_hi_f)]` while reusing cached endpoint evaluations (preserving the empty-queue `defer` guard).
- **Regression test (`test_manifold_v2.py`):** Added `test_interval_bound_shortened_queue_reconstructs_full_coverage` covering `[0, 1/64]`, `[0, 0]`, and positive control.
- **Unit tests:** `58/58 OK` (`test_manifold_v1.py` + `test_manifold_v2.py`, run with `OPENBLAS_NUM_THREADS=2`).
- **Script:** `research_round126.py` (`OPENBLAS_NUM_THREADS=2`, `13.59s`).
- **Artifact:** `runs_v3/research_round126/results.json` (`SHA-256: 0cd0c86020c034120197e228dac8c0db90cf8499d66b846a66b4a0b85d87c375`).

## #1 & #2 · Critical · Shortened-queue fault injection & sample 345 resumption

| Mode | Decision | Version | Index value | Result |
|---|---|---:|---:|---|
| `intact` (`[0, 1]`) | `reject` | `0` | `0.00` | **`ok = True`** |
| `empty` (`[]`) | `defer` | `0` | `0.00` | **`ok = True`** |
| `partial` (`[0, 1/64]`) | **`reject`** | **`0`** | **`0.00`** | **`ok = True`** |
| `wrong` (`[0, 0]`) | **`reject`** | **`0`** | **`0.00`** | **`ok = True`** |
| `positive` (all `0.8`) | **`accept`** | **`1`** | **`0.30`** | **`ok = True`** |

Sample 345 (`alpha = 0.05`): `cap = 32` (`11` chunks) and `cap = 64` (`6` chunks) both finish with **`325` unique evaluations** and **`accept`**.

## #3 · Critical · Fault-matrix re-verification

All **6/6** Round 124 unified worker scenarios pass **`ok = True`**.

## #4 · Critical · 10,000-session statistical write-risk validation

10,000 independent null sessions × 10 sequential steps through `verify_probe_only_interval_bound(..., return_state=True)` under ledger `α_j = 0.05 / (j(j+1))`:

- `false_sessions`: **`209 / 10,000`** (`0.0209`)
- `one_sided_95_upper`: **`0.0234`** (`<= 0.05`: **`True`**)
- `defers`: **`5`**

## #5 · High · Fixed `@16` / `@32` vs adaptive `16 → 32` (`N = 100,000`, 3 seeds × 250 queries)

- `@16`: **`750 / 750`**
- `@32`: **`750 / 750`**
- `adapt16 → 32`: **`750 / 750`** (`mean_candidates = 28.97`)
