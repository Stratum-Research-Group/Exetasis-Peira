# Research Round 167 — Exactly-Once Concurrent Draining, Validate-Before-Mutation, Single-Lock Atomic Reads & Auth Failover

**Review commit addressed:** `adec0fc` (Round 166 review)
**Base commit:** `83f5eb5b713e45c0d9af21d30363f3e2e1235991`
**Worker:** `round167_worker.py` (extends `round166_worker.py`)
**Keep autonomous permanent writes in shadow mode.**

## Changes in `round167_worker.py`
1. **Exactly-once concurrent outbox draining (`#1`, `adec0fc`):**
   - `init_outbox_db_v167` persists `(n_facts, dim)` bounds in `outbox_meta` and adds `source_outbox_seq INT UNIQUE` on `mixed_events`.
   - `drain_outbox_exact_once_v167` acquires `BEGIN IMMEDIATE` **before** selecting the earliest pending row, rechecks status, inserts with unique `source_outbox_seq`, and marks `outbox.status='done'` (asserting `rowcount == 1`) in one atomic write transaction.
2. **Validate before mutation (`#2`, `adec0fc`):**
   - `enqueue_outbox_mutation_v167` runs inside `BEGIN IMMEDIATE`, resolves identical retries first, then validates strict `int` `fid`/`rev`, exact finite 1D shape matching persisted `dim`, `0 <= fid < n_facts`, and `rev == cur_rev + 1` **before** mutating `kv_state` or `outbox`.
3. **Single-lock atomic read consistency (`#4`, `adec0fc`):**
   - `retrieve_consistent_read_v167` loads checkpoint, `store_meta.auth_rev`, `row_eligibility`, and scores inside a single cross-process lock, returning `(generation, auth_rev, results)` with zero split-read window.

## Results — `research_round167.py` (`runs_v3/research_round167/results.json`)
- **#1 Concurrent drainers (`3/3`):** `2d_1p`, `8d_8p`, and `32d_16p` all produced exact-once publication (`total_drained == events == unique_sources == n_pending`, `pending_left=0`, valid strict replay).
- **#2 Validate before mutation (`7/7`):** `duplicate_revision`, `jump_17`, `short_vector`, `negative_fid`, `bool_fid`, `nan_vector` all rejected with `kv_state`/`outbox` unchanged; `same_rev_race_one_winner` gave exactly `1` win and `1` reject.
- **#4 Atomic read consistency (`100` `Barrier(2)` trials):** `gen1=53`, `gen2=47`, `mixed=0`, `refused=0`, `writer_errors=0`.
- **#8 Auth failover:** `stale_refused=True`, `missing_floor_refused=True`, `current_blocks_revoked=True`.

### Unit Tests
- `tests/` discovery: **47/47 OK** (`6.888s`).
