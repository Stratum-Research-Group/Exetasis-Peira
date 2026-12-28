# Research Round 165 — Authorization Freshness, Strict Mixed-Event Validation, Outbox Recovery & Revision Freshness

**Review commit addressed:** `ba4a1bf` (Rounds 161–164 review)
**Base commit:** `006f8bbcdcb71df21771ff971e6f5e1118aa10b6`
**Worker:** `round165_worker.py` (extends `round161_worker.py`)
**Keep autonomous permanent writes in shadow mode.**

## Changes in `round165_worker.py`
1. **`retrieve_pinned_snapshot_v165` (`#1`, `ba4a1bf`):**
   - Rejects supplying the pin snapshot DB itself as `live_stg_p` (resolved path + `os.path.samefile`).
   - Requires `row_eligibility` table to exist in `live_stg_p` (refuses same-store DB missing eligibility schema).
   - Enforces independent `expected_min_auth_rev` against `store_meta.auth_rev` (refuses stale same-store backups).
2. **`verify_and_replay_mixed_ledger_v165` (`#2`, `ba4a1bf`):**
   - Validates known event kind (`VALID_MIXED_EVENT_KINDS`), valid `fact_id` range (`0..n_facts-1`), exact finite `list` vector length (no NumPy broadcasting), strict `rev == revs[fid] + 1` transition, and previously committed original op reference for `idempotent_replay`.

## Results — `research_round165.py` (`runs_v3/research_round165/results.json`)
- **#1 Authorization freshness (`4/4`):** `fresh_live_db_blocks_revoked=True`, `pin_db_as_live_refused=True`, `missing_eligibility_table_refused=True`, `stale_backup_refused=True`.
- **#2 Strict mixed-event validation (`6/6`):** valid mixed sequence (`accept`, `idempotent_replay`, `repair`, `reconstruction`, `revoke`, `reinstate`, `retire`) passed; all 5 malformed controls from `round164_controls.txt` rejected (`single_element_broadcast`, `negative_fact_id`, `revision_jump_17`, `unknown_event_kind`, `replay_nonexistent_op`).
- **#3 Atomic transactional outbox recovery:** `rc=(73, 0, 0)` — forced `os._exit(73)` after atomic mutation + outbox persist, fresh restart without parent pipe, double idempotent retry, exact serial parity (`revs=[1, 0, 0, 0]`, `val=0.3`).
- **#4 Identical-score distinct revisions:** `gen=(1, 2)` carrying identical score `0.30` cleanly distinguished by generation.

### Unit Tests
- `tests/` discovery: **47/47 OK** (`6.510s`).
