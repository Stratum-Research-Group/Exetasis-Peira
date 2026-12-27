# Research Round 117 — Concurrent Publication Journal, Reserve-First Enforcement, Deferral Characterization, Adaptive INT4 Shortlist, and Age-Conditioned Temporal Prediction

Addresses review commit `6d785b939d596a72cae3524fd65fac09bc58b494` against parent `6eddd54a07dfac42fcfad8823029a8d614b2ec50`.

## Summary

- **Code changes (`manifold_v2.py`):**
  - Added transactional SQLite `PublicationJournal` (`PRIMARY KEY (session_id, idempotency_key)`, `BEGIN IMMEDIATE`, `PRAGMA synchronous = FULL`) for exact-once multi-process publication logging.
  - Included canonical `committed_keys_json` in `ImmutableIndexStoreV2._snapshot_digest` so equal-array snapshots with distinct committed keys conflict instead of silently dropping keys (while preserving loading of older checkpoints).
- **Unit tests:** `54/54 OK` (`test_manifold_v1.py` + `test_manifold_v2.py`, run with `OPENBLAS_NUM_THREADS=2`).
- **Benchmark:** `OPENBLAS_NUM_THREADS=2 HF_HUB_OFFLINE=1 ~/clutch-venv/bin/python research_round117.py` (`6.87s`).
- **Artifact:** `runs_v3/research_round117/results.json` (`SHA-256: fadbbc9cf41821f76d3d0d6e4629bf581a3c068f6eef5b9ffcb94a2f72e9b4ee`).

## Q1 · Critical · Concurrent multi-process recovery & snapshot key-map identity

After crashing with `os._exit(73)` immediately after `save_checkpoint`:

| Concurrent recovery workers | Index version | Reservations | Journal records | Exact once |
|---:|---:|---:|---:|---|
| 2 | **1** | **1** | **1** | `True` |
| 8 | **1** | **1** | **1** | `True` |

Equal-array distinct-key conflict (`A` vs `B` from the same parent): writer `B` raises `ValueError`, and durable keys remain `['A']`.

## Q2 · Critical · Reserve before evaluating the committed update

| Case | `alloc_j` | `α` | Decision | Bound |
|---|---:|---:|---|---:|
| `t=2.5, df=4` at default `α` | — | `0.05000` | `accept` | `+0.26032` |
| `t=2.5, df=4` at ledger first `α` | 1 | `0.02500` | **`reject`** | `-0.19548` |
| `docA:rev2` (distinct update ID) | 2 | `0.00833` | **`accept`** | `+0.34407` |

Only `docA:rev2` was recorded in `PublicationJournal` (`journal_records = 1`, `zero_pubs_on_reject = True`).

## Q3 · High · Characterization of the single Round 116 deferral

`fresh_rotation_116300`, `β = 0.19`, `sample_index = 345` (`rank = 2`, `smallest_sv = 1.0`, `largest_sv = 1.0`):

| `max_evals` | Decision | Evals | Worst ρ | Bound |
|---:|---|---:|---:|---:|
| 100 | `defer` | 100 | `0.000061` | `+4.968e-05` |
| 300 | `defer` | 300 | `0.052979` | `+2.062e-06` |
| 1,000 | **`accept`** | **335** | `0.052979` | `+2.062e-06` |
| 3,000 | **`accept`** | **335** | `0.052979` | `+2.062e-06` |

## Q4 · High · Adaptive INT4 shortlist with exact Cauchy–Schwarz error bound

All **567** eligible held-out paragraphs (`int4_vec_scale_bytes = 109,998 B`, `err_bound_bytes = 2,268 B` — `4 B/vec`, `fp32_backing_bytes = 870,912 B`), 160 queries/prefix:

| Prefix | Fixed top-4 FP32 agree | Adaptive exact FP32 agree | Adaptive gold top-1 | Mean / p95 / max reranked |
|---|---:|---:|---:|---:|
| 30% | 160/160 | **160/160** | 122/160 | 7.04 / 30.0 / 53 |
| 60% | 160/160 | **160/160** | 142/160 | 4.83 / 26.0 / 29 |
| 90% | 160/160 | **160/160** | 146/160 | 4.77 / 26.0 / 29 |

Reranking with the upward-rounded per-document error bound `||d_i - d_hat_i||_2` certifies **480/480 (100%)** exact FP32 top-1 agreement while inspecting only **0.8–1.2%** of the 567-document pool on average.

## Q5 · High · Age-conditioned temporal predictor (50-step bins, 8 neutral prior obs)

| Seed / Streams | Cell | Pooled decay | Pooled age | Age stream mean ± 95% HW | Neutral |
|---|---|---:|---:|---:|---:|
| `116599` (40) | `hot_150` | 0.31288 | **0.24161** | `0.24153 ± 0.00593` | 0.25000 |
| `116599` (40) | `hot_750` | **0.14774** | 0.17608 | `0.17608 ± 0.01057` | 0.25000 |
| `116599` (40) | `rare_150` | 0.37473 | **0.24885** | `0.24880 ± 0.00338` | 0.25000 |
| `116599` (40) | `rare_750` | **0.14975** | 0.22066 | `0.22102 ± 0.00820` | 0.25000 |
| `117500` (100) | `hot_150` | 0.28707 | **0.23279** | `0.23285 ± 0.00395` | 0.25000 |
| `117500` (100) | `hot_750` | **0.12259** | 0.15943 | `0.15969 ± 0.00676` | 0.25000 |
| `117500` (100) | `rare_150` | 0.37739 | **0.24927** | `0.24952 ± 0.00277` | 0.25000 |
| `117500` (100) | `rare_750` | **0.15658** | 0.22057 | `0.22089 ± 0.00572` | 0.25000 |
