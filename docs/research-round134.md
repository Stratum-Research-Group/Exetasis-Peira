# Research Round 134 (Part 1) — Temporal-Integrity, Atomic Stage-to-Intent, Owner-Bound Unified Worker (`round134_worker.py`)

Addresses Critical items **#1, #2, #3, #4** and High item **#5** from review commit `37031e8` against parent `4e6076cff883fcd8b4bd1190ad9dfd65d32dd06e`.

## Summary

- **Worker:** `round134_worker.py` (`worker_sha256`: `06fe86c9a206b3a252f59bf590acd40834d888a3586442f910e4aa5717bfcae5`).
- **Verification script:** `research_round134.py` (`OPENBLAS_NUM_THREADS=2`, `0.54s`, `script_sha256`: `5ac9547e2be9e6d3db6d89a69a51400e221ac681503f992f0625137c01cb6e24`).
- **Artifact:** `runs_v3/research_round134/results.json` (`SHA-256: 8ee5a33b769bd51328fa18b75da66a678345ebdff3e4b34f10587b05a4b382d6`, `MANIFEST.sha256`: `results.json: OK`).

## Fixes in `round134_worker.py`

1. **Prevent stale resumption & rollback (`#1`):** Rechecks live `cur_rev == expected_base_rev` and exact `np.array_equal(mv_now.mem[fact_id], m_base)` on **every** resume under the cross-process lock; marks superseded proposals `stale_rejected` without modifying memory, index, or journal.
2. **Atomic stage-to-intent commit (`#2`):** `put_stage_atomic` writes the accepting stage row and `proposals.status = 'pending_apply'` in **one** SQLite transaction.
3. **Immutable query & request identity (`#3`):** Persists `x_q_json` on each proposal and validates exact `np.array_equal(x_q, saved_xq)` and `np.array_equal(m_base + delta, target)` before returning replay success or running stages.
4. **Session ownership during recovery (`#4`):** Persists `session_id` on each proposal; `_drain_pending_owned` refuses any foreign session attempt with `ValueError` (zero foreign journal rows, zero foreign effects).
5. **Exact small-update preservation (`#5`):** Replaces default `np.allclose` (`rtol=1e-5`) with exact `np.array_equal` on FP64 memory and explicit FP32 cast comparison on the index.

## Verification results

- **`#1` A/B/C rollback reproducer:** A awaits → B commits `0.50` (`rev 2`) → A resumes → **`stale_rejected`** → C adds `0.10` → **`revs = [2, 3], mem = 0.60, idx = float32(0.60)`** (`ok=True`).
- **`#2` Atomic stage→intent crashes:** `after_stage_saved`, `after_mem_replace`, `after_idx_save`, `after_journal` all exited `73` and recovered cleanly (`ok=True`).
- **`#3` Query identity guard:** `query_change_rejected=True`, `pubs_after=0` (`ok=True`).
- **`#4` Session ownership:** `foreign_refused=True`, `foreign_jnl_len=0`, `owner_jnl_len=1` (`ok=True`).
- **`#5` Small update `+2e-6`:** `mem = 0.300002` (exact FP64), `idx = 0.30000200867652893` (exact FP32 cast) (`ok=True`).

## Open items

- 30-crash/cut contention matrix directly on `round134_worker.py` + repeat seed `132400` + Windows replay.
- `#6` High: Isolate read ordering, merging, and cache state over 20+ randomized paired runs.
