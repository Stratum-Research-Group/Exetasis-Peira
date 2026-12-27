# Research Round 125 — Rank-Change Empty-Queue Fix, Corrupted-Queue Guard, and Near-Cutoff Verification

Addresses Critical items **#1–#4** from review commit `72c648fa1830dde847a90f35bf9f6ed8b75b9527` against parent `5730328937f4b4fdc17eea27038b1ec62993ad0c`.

## Summary

- **Code fixes:**
  - `manifold_v2.py`: `verify_probe_only_interval_bound` now returns `state = None` on endpoint rank failure (`not ok_a` / `not ok_b`) and unsplittable intervals (`mid == a or mid == b`), and refuses to accept from any caller-supplied `state` with an empty `pending` queue.
  - `research_round124.py`: `_put_decision_and_iv_tx` deletes obsolete `iv_states` rows for any non-resumable defer (`iv_state is None`) in the same SQLite transaction.
- **Regression test (`test_manifold_v2.py`):** Added `test_interval_bound_rank_change_and_empty_queue_never_accept`.
- **Unit tests:** `57/57 OK` (`test_manifold_v1.py` + `test_manifold_v2.py`, run with `OPENBLAS_NUM_THREADS=2`).
- **Script:** `research_round125.py` (`OPENBLAS_NUM_THREADS=2`, `1.47s`).
- **Artifact:** `runs_v3/research_round125/results.json` (`SHA-256: 1b886d1a8ce750796601e19a9edd4d55791fc85e1a903fc0563396466cd44f10`).

## #1 · Critical · Exact rank-change reproducer through `_worker_v124`

| Counts, `ε` | Call 1 / Call 2 | Version | Value | `iv_states` cleared | Result |
|---|---|---:|---:|---|---|
| `(16, 2e-10)` | **`['defer', 'defer']`** | **0** | **`0.0`** | `True` | **`ok = True`** |
| `(1, 2e-10)` | **`['reject', 'reject']`** | **0** | **`0.0`** | `True` | **`ok = True`** |
| `(16, 1e-8)` | **`['reject', 'reject']`** | **0** | **`0.0`** | `True` | **`ok = True`** |

## #2 · Critical · Corrupted / empty pending queue guard

Passing `{"cache": {}, "pending": [], "worst_rho": 0.0, "worst_bound": None}` to `verify_probe_only_interval_bound` returns **`defer`** with `state = None` (`ok = True`).

## #3 · Critical · Unified fault-matrix re-verification

All **6/6** Round 124 scenarios (`before_memory`, `after_memory`, `foreign`, `cache_gap`, `missing_direction`, `covered_control`) pass **`ok = True`**.

## #4 · Critical · Near-cutoff singular-value ratio sweep

Across `ε ∈ {5e-11, 1e-10, 2e-10, 5e-10, 1e-8}` with counts `(16, 1, 1)`: **`false_accepts = 0 / 5`**.
