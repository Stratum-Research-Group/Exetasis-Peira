# Research Round 133 (Part 1) — Crash-Safe, Lock-Coordinated Unified Staged Worker (`round133_worker.py`)

Addresses Critical items **#1, #2, #3, #4** and High item **#5** from review commit `004baee` against parent `486acb3d560a21fbedd4356b3963d61ef6f6dde1`.

## Summary

- **Worker:** `round133_worker.py` (`worker_sha256`: `1661c6e1e4a545aa4bf2c510e6ea814015dbfa0f06b9d934a9244a655a200bff`).
- **Verification script:** `research_round133.py` (`OPENBLAS_NUM_THREADS=2`, `0.65s`, `script_sha256`: `19589e61ef9a57b6df21ce0012e77ddad7d885e68aa8e699be0b64a7c3068e60`).
- **Artifact:** `runs_v3/research_round133/results.json` (`SHA-256: 1fe2c14455444d339bd5be66e75f37a3ff81a75a999db0b3962d3797d54a9d39`, `MANIFEST.sha256`: `results.json: OK`).

## Fixes in `round133_worker.py`

1. **Durable pending-apply draining (`#1`):** Persists accepted intent `(prop_id, fact_id, expected_base_rev, target_rev, m_base, target, policy_hash, stage_sizes, stage_weights, rep)` in SQLite `proposals` with `status='pending_apply'` before replacing `mem.json`. `_drain_pending` runs on entry under lock before admitting new work and always completes `mem.json → idx.npz → jnl.record_once → status='committed'`.
2. **Cross-process coordination & exact base revision (`#2`):** Holds `_cross_process_file_lock(Path(ck_p + ".tx"))` across the entire worker call and requires `cur_rev == expected_base_rev` and `target_rev > expected_base_rev`.
3. **Exact SQL + JSON journal attribution (`#3`):** Passes `int(fact_id)` to the SQL `fid` slot and `int(target_rev)` to the SQL `vid` slot (fixing the Round 132 bug that passed `cur_rev` to `fid`).
4. **Immutable policy & request identity (`#4`):** Validates finite, non-negative, unit-sum `stage_weights` and checks saved `(fact_id, expected_base_rev, target_rev, m_base, target, stage_sizes, stage_weights, rep)` before returning replay success. Asserts cumulative `SUM(alpha_s) <= alpha_j`.
5. **Arrival-order preservation (`#5`):** Persists `batch_order_json` per stage so late-arriving lower-numbered batch IDs never alter a consumed prefix.

## Verification results

- **`#1` 4-boundary crash recovery (double retry):** `after_stage_saved`, `after_mem_replace`, `after_idx_save`, and `after_journal` all exited `73` and recovered to **`mem=0.30, idx=float32(0.30), jnl=1, spent=0.025`** (`ok=True`).
- **`#2` Concurrent unified writers:** `two_fact_both_survive=True`, `stale_same_fact_rejected=True` (`ok=True`).
- **`#3` SQL/JSON journal parity** (facts `0, 2, 7`, skipped revisions `2, 5, 3, 4`): `records=5, mismatches=0` (`ok=True`).
- **`#4` Immutable policy guards:** `negative=True, non_unit=True, empty=True, non_advancing_rev=True, mixed_policy_rejected=True, changed_committed_rejected=True` (`ok=True`).
- **`#5` Out-of-order batch arrival** (ID `0` prepended after `1..8` consumed): `ord1 == ord2 == [1, 2, 3, 4, 5, 6, 7, 8]` (`ok=True`).

## Open items

- 120-crash 4-cut contention matrix directly on `unified_staged_worker_v133` + Windows replay of `#1–#5`.
- `#6` High: End-to-end retrieval under genuine bounded physical cache pressure.
