# Research Round 119 — Durable Decision Persistence, Stale Revision Protection, Autonomous Recovery, Canonical Request Identity, and Multi-Process Contention

Addresses Critical integrity items **#1–#4** (plus **#5** contention) from review commit `2b5c73e54792daf43de787e667e5971d8edbaf9f` against parent `2a77236314833c9928b90b16ff48351d6d571d94`.

## Summary

- **Code changes (`manifold_v2.py`):**
  - Added `canonical_request_hash(...)` computing a SHA-256 identity from typed request inputs (`session_id`, `update_id`, `fid`, `vid`, `prop_vec`, `X_probe`, `Y_probe`, `batch_ids`, `x_query`, `policy`).
  - Added transactional SQLite `DecisionStore` (`PRIMARY KEY (session_id, update_id)`, `BEGIN IMMEDIATE`, `PRAGMA synchronous = FULL`) persisting the verified decision and committed target **before** mutating memory or index, with `list_pending()` and `mark_committed()`.
- **Unit tests:** `55/55 OK` (`test_manifold_v1.py` + `test_manifold_v2.py`, run with `OPENBLAS_NUM_THREADS=2`).
- **Benchmark:** `OPENBLAS_NUM_THREADS=2 ~/clutch-venv/bin/python research_round119.py` (`0.82s`).
- **Artifact:** `runs_v3/research_round119/results.json` (`SHA-256: 256e24350a52455f78ac005fee91129d78daa8932a36d6e7f69af4b05b9be008`).

## #1 · Critical · Durable decision persistence

Replayed twice after each exact `2b5c73e` fault cut:

| Cut point | First exit | Retry 1 / Retry 2 | `memory[0,0]` | `index[0,0]` | Version | Journal rows | Reservations |
|---|---:|---|---:|---:|---:|---:|---:|
| After `mem.json` replace | 73 | `accept` / `accept` | **`0.3`** | **`0.3`** | **1** | **1** | **1** |
| After `idx.npz` replace | 73 | `accept` / `accept` | **`0.3`** | **`0.3`** | **1** | **1** | **1** |
| After `normal` completion | 0 | `accept` / `accept` | **`0.3`** | **`0.3`** | **1** | **1** | **1** |

## #2 · Critical · Stale revision protection

- `v2 → v1` (`0.8X` targets): `v2` published (`journal_vids_fact0 = [2]`), `v1` returned **`stale_rejected`** with **0** new publications.
- Shuffled `[5, 2, 4, 5, 1, 3, 2]` on fact `1`: only strictly monotone accepted revision published (`journal_vids_fact1 = [5]`).

## #3 · Critical · Autonomous crash recovery (`reconcile_pending`)

After exiting (`os._exit(73)`) immediately following `mem.json` replacement, running `reconcile_pending()` with **zero client retries** reconciled cleanly:

- `reconciled_count = 1`, `memory[0,0] = 0.3`, `index[0,0] = 0.3`, `version = 1`, `journal_records = 1`, `pending_after = 0`.

## #4 · Critical · Canonical request identity

Mutating each of the **8** fields (`fid`, `vid`, `prop_vec`, `X_probe`, `Y_probe`, `batch_ids`, `x_query`, `policy`) under a reused `update_id` raised `ValueError` **8/8** times before mutating memory, index, or journal (`index_version = 1`).

## #5 · High · Multi-process contention

| Concurrent OS workers | Accepted | Index version | Journal versions | Wall ms | Exact once |
|---:|---:|---:|---|---:|---|
| 2 | 2 | **2** | `[1, 2]` | 127.3 | `True` |
| 8 | 8 | **8** | `[1, 2, 3, 4, 5, 6, 7, 8]` | 286.6 | `True` |

## Open Round 119 items

Items **#6–#18** (deferred-evidence resumption, resumable interval verification, pruning wall-time comparison, numerical boundaries, correlation mismatch, retrieval economics at 10k/100k, block pruning, finite-precision rounding, SciFact/NFCorpus transfer, competitive forecasting, phase recovery, sparse feedback, and integrated shadow run) remain open for subsequent rounds.
