# Research Round 169 — Immutable Journal Export, Serialized DB Init, Incomplete Schema Refusal, Live Failover Floor & Exact Penalty Precision

**Review commit addressed:** `0b3053e` (Round 168 review)
**Base commit:** `b3a41c6b41405a4be0fd8370b6e96263060bf535`
**Worker:** `round169_worker.py` (extends `round168_worker.py`)
**Keep autonomous permanent writes in shadow mode.**

## Changes in `round169_worker.py`
1. **Exact historical export (`#1`, `0b3053e`):**
   - `export_journal_to_outbox_v169` exports strictly from the immutable `publications` journal (`ORDER BY rowid ASC`) using each event's own recorded `committed_value` — never live `mv.mem[fid]`. Delayed exports of revision 1 after revision 2 commits preserve `[0.30, 0.60]` identically.
2. **Serialized bootstrap init + incomplete schema refusal + partial index (`#2`, `#3`, `#6`, `0b3053e`):**
   - `init_outbox_db_v169` runs under `_cross_process_file_lock(Path(str(db_p) + ".init.lock"))` (eliminating concurrent WAL/bootstrap lock races across threads & processes).
   - Distinguishes new empty DBs from existing DBs with missing/partial `outbox_meta` keys (`n_facts`, `dim`, `schema_version`).
   - Installs `idx_outbox_pending` partial index directly during initialization.
3. **Mandatory live failover auth floor (`#4`, `0b3053e`):**
   - `retrieve_consistent_read_v169` enforces `expected_min_auth_rev` by default (`require_auth_rev=True`) on the live serving path.
4. **Exact unrounded penalty precision (`#8`, `0b3053e`):**
   - `compute_min_feasible_penalty_v169` rejects nonfinite margins and returns exact unrounded `float64` `min_feasible_c`.

## Results — `research_round169.py` (`runs_v3/research_round169/results.json`)
- **#1 Delayed export:** `revs=[1, 2]`, `vals=[0.3, 0.6]`, retry `exp2={'enqueued': 0, 'skipped_existing': 2, 'drained': 0}`.
- **#2 Concurrent init races (`100` fresh DBs):** `matching_passed=50/50`, `conflicting_passed=50/50`, `unhandled=0`.
- **#3 Incomplete schema recovery (`4/4`):** `missing_dim`, `missing_n_facts`, `missing_schema_version`, `missing_all_meta` all refused.
- **#4 Live failover floor:** `omit_refused=True`, `stale_refused=True`, `curr_ok=True`.
- **#6 Fresh init pending index:** `['SCAN outbox USING INDEX idx_outbox_pending']`.
- **#8 Exact penalty precision (`[0.20, 0.11, 0.0400004]`):** `exact_c=0.0400004`, `reported_losses=2`, `deployed_losses=2`, `nan_rejected=True`.

### Unit Tests
- `tests/` discovery: **47/47 OK** (`5.624s`).
