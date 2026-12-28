# Research Round 166 — Chronological Outbox Draining, Operation Identity Binding & Mandatory Authorization Revision

**Review commit addressed:** `999df68` (Round 165 review)
**Base commit:** `f6c7535d3fce933562d3d138096473b439eba927`
**Worker:** `round166_worker.py` (extends `round165_worker.py`)
**Keep autonomous permanent writes in shadow mode.**

## Changes in `round166_worker.py`
1. **Chronological outbox draining (`#1`, `999df68`):**
   - `init_outbox_db_v166` defines `outbox_seq INTEGER PRIMARY KEY AUTOINCREMENT` and `op_id TEXT UNIQUE NOT NULL`.
   - `drain_outbox_chronological_v166` drains strictly by `ORDER BY outbox_seq ASC` (never alphabetical `op_id`), guaranteeing `Z (rev 1, 0.30)` then `A (rev 2, 0.60)` emits `[1, 2]` across mid-drain crashes and retries.
2. **Complete operation identity binding (`#2`, `999df68`):**
   - `enqueue_outbox_mutation_v166` rejects empty `op_id`, accepts identical retries as a no-op (`False`), and rejects duplicate `op_id`s with changed `fid`, `rev`, or `value`.
   - `verify_and_replay_mixed_ledger_v166` enforces nonempty `str` `op` IDs, rejects duplicate mutation `op_id`s, validates `idempotent_replay` against original `(fid, rev, value_sha256)`, and explicitly calls `conn.close()` in `try/finally` (Windows cleanup safety without forced GC).
3. **Mandatory authorization revision floor (`#3`, `999df68`):**
   - `update_eligibility_atomic_v166` atomically updates `row_eligibility` and increments `store_meta.auth_rev`.
   - `retrieve_pinned_snapshot_v166` requires `expected_min_auth_rev` by default (`require_auth_rev=True`), refusing omitted floors.

## Results — `research_round166.py` (`runs_v3/research_round166/results.json`)
- **#1 Chronological outbox:** `ok=True`, `z_then_a_revs=[1, 2]`, `z_then_a_final_val=0.6`, `pending_left=0`, `rc_mid_drain_crash=73`, `interleaved_ok=True`.
- **#2 Operation identity binding (`5/5`):** `identical_retry_noop=True`, `empty_op_id`, `dup_op_changed_fid`, `dup_op_changed_rev`, `dup_op_changed_value` all rejected.
- **#3 Mandatory auth revision (`4/4`):** `atomic_auth_rev_increment=True`, `omitted_floor_refused=True`, `stale_backup_refused=True`, `fresh_live_db_blocks_revoked=True`.

### Unit Tests
- `tests/` discovery: **47/47 OK** (`6.795s`).
