# Research Round 161 — Fail-Closed Pinned Authorization, Terminal Replay Binding & Strict 450-Run Availability Benchmark

**Review commit addressed:** `a3c606c` (Round 160 interim review)
**Base commit:** `381bbc924e5ba0a998cdba282ceb5bc04501ac5c`
**Worker:** `round161_worker.py` (extends `round160_worker.py`)
**Keep autonomous permanent writes in shadow mode.**

## Changes in `round161_worker.py`
1. **Fail-closed live authorization & manifest cross-validation (`#4`, `a3c606c`):**
   - `capture_pinned_snapshot_v161` uses SQLite's online `backup()` API under the store lock so committed WAL data is captured cleanly.
   - `retrieve_pinned_snapshot_v161` strictly requires a valid live authorization DB (`require_live_auth=True`): refuses missing, unreadable, empty/schema-incomplete (`store_meta`/`store_id` missing), or unrelated (`live.store_id != pin.store_id`) DBs.
   - Cross-checks `pin_manifest.json` `(store_id, ckpt_version)` against the loaded checkpoint, sidecar, and snapshot DB (rejects forged manifest edits such as `1 → 99`) and returns `generation` from the verified checkpoint object itself.
2. **Terminal replay binding (`#1`, `a3c606c`):**
   - `verify_and_replay_events_v161` binds replay to `(expected_terminal_ver, expected_terminal_event_hash, expected_session_id)` unless explicit `allow_prefix=True` diagnostic mode is set. Rejects truncation to 1 or 0 events and valid same-size foreign histories.

## Results

### Part 1 — `research_round161.py` (`runs_v3/research_round161/results.json`)
- **#4 Fail-closed pinned auth (`6/6` passed):**
  - `wal_backup_captured_committed_data=True`
  - `correct_live_db_blocks_revoked=True`
  - `missing_live_db_refused=True`
  - `empty_live_db_refused=True`
  - `unrelated_live_db_refused=True`
  - `forged_manifest_version_99_refused=True`
- **#1 Terminal binding & truncation (`4/4` passed):**
  - `full_history_passes=True`
  - `truncate_to_1_rejected=True` (explicit `allow_prefix=True` diagnostic mode returns `[1]`)
  - `truncate_to_0_rejected=True`
  - `foreign_same_size_history_rejected=True`

### Part 2 — `research_round161_part2.py` (`runs_v3/research_round161_part2/results.json`)
- **#3 + #5 Strict 450-run `Barrier(3)` availability benchmark** (populated v1 baseline `0.30`, crashing during v2 `0.30 → 0.60`, strict response check inside every timed branch, exact `[seed_v1, op_rec, op_unrel]` contiguous journal verification):
  - `bad_content=0`, `writer_errors=0`, `unfinished=0`, `bad_journals=0`.
  - `immediate_refusal` (current v1/v2 read): `curr=142`, `ref=8`, `p50=9.755 ms`, `p95=22.199 ms`, `p99=28.881 ms`.
  - `bounded_retry` (waits for verified current v2 `0.60`): `curr=150/150`, `ref=0`, `p50=13.56 ms`, `p95=23.153 ms`, `p99=31.684 ms`.
  - `pinned_snapshot` (historical v1 `0.30` with fail-closed live auth): `hist=150/150`, `ref=0`, `p50=4.672 ms`, `p95=5.973 ms`, `p99=7.955 ms`, `capture_p50=0.908 ms` (**3.98× lower p99 than `bounded_retry`**, reflecting historical v1 vs current v2 read contracts).

### Unit Tests
- `tests/` discovery: **47/47 OK** (`5.666s`).
