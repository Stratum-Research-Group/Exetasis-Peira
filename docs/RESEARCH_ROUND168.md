# Research Round 168 — Fail-Closed Live Metadata, Consistent Auth Snapshot, Immutable Schema, Observable Drainer Failures & Minimum Feasible Penalty

**Review commit addressed:** `69f574c` (Round 167 review)
**Base commit:** `e84a1008272d58fba9704853318677df6a60f9fb`
**Worker:** `round168_worker.py` (extends `round167_worker.py`)
**Keep autonomous permanent writes in shadow mode.**

## Changes in `round168_worker.py`
1. **Immutable persisted schema (`#3`, `69f574c`):**
   - `init_outbox_db_v168` requires strict positive integer `(n_facts, dim, schema_version)`, uses `BEGIN IMMEDIATE` + `INSERT` (never `INSERT OR REPLACE`), is idempotent only for identical parameters, and refuses any mismatch without modifying tables.
2. **Fail-closed live metadata & consistent auth snapshot (`#1` & `#2`, `69f574c`):**
   - `retrieve_consistent_read_v168` runs inside a single cross-process checkpoint lock AND a single SQLite `BEGIN` read snapshot transaction. Strictly refuses missing `store_meta`, `store_id`, `ckpt_version`, `ckpt_sha256`, `auth_rev`, or `row_eligibility` table on populated stores (while allowing a valid empty `row_eligibility` table).
3. **Minimum feasible penalty calibration (`#8`, `69f574c`):**
   - `compute_min_feasible_penalty_v168` computes `c = max(0, desc[floor(alpha * n)])` over the **complete** active margin distribution instead of positive-only quantiles.

## Results — `research_round168.py` (`runs_v3/research_round168/results.json`)
- **#1 Incomplete live metadata (`6/6`):** missing `row_eligibility`, `ckpt_version`, `ckpt_sha256`, `auth_rev` all refused; valid empty `row_eligibility` allowed; revoked fact blocked.
- **#2 Consistent auth snapshot (`100` `Barrier(2)` trials):** `pre=0`, `post=100`, `mixed=0`.
- **#3 Immutable schema (`7/7`):** identical reopen OK; `4D → 1D`, `n_facts 4 → 2`, `zero_dim`, `bool_dim` all refused without mutating tables; conflicting init race produced exactly `1` winner / `1` reject.
- **#5 Observable drainer failure:** injected `RuntimeError` inside 1 of 4 concurrent drainers caught cleanly (`obs=True`), replay valid `[2, 2, 2, 2]`, clean restart drained `0` duplicates.
- **#8 Minimum feasible penalty (`69f574c` 200-query fixture `[0.20, 0.11, 0.04]`):** `pos_only=0.1982` (`1/200` losses) vs `min_feasible=0.04` (`2/200` losses).

### Unit Tests
- `tests/` discovery: **47/47 OK** (`4.901s`).
