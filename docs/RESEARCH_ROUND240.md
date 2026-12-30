# Research Round 240

- **Review baseline:** `9652adc` (independent native Windows review of Round 239 through `3030c23`)
- **Frozen worker:** `round240_worker.py` (`sha256=b0de191a0dfba688f76f56b87f1d9672df13d063c788d40608a793dea9065235`) — **immutable after Phase A**

## Phase A — End-to-End SQLite Deadlines, Normalized Recovery Semantics & Partial Mutation Reporting (`#1`, `#2`, `#3`, `#4`)

- **Script:** `research_round240_phaseA.py`
- **Results:** `runs_v3/research_round240_phaseA/results.json` (`sha256=3b1779039ecb66983895767e9b5232907297c35bb548b965d2447893965df4ff`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Root-cause fixes in `round240_worker.py`:**
  1. **`#1/#2` End-to-end single absolute deadline:** Replaced delegation to unbounded `recover_and_reconcile_v225` with direct `_recover_core_v240` propagating one monotonic `deadline` to every `sqlite3.connect(timeout=rem)`, `PRAGMA busy_timeout`, `BEGIN IMMEDIATE`, journal read/write, sidecar write, and ledger sync.
     - Post-preflight exclusive SQLite lock (`_after_lock_hook`, `350 ms` hold) vs `25 ms` deadline: **`25.1 ms`** (`ok=False, reason=sqlite_lock_timeout, mutated=False, requires_retry=True`, previously `375 ms`).
     - Already-held exclusive SQLite lock (`350 ms` hold) vs `25 ms` deadline: **`24.6 ms`** (`ok=False, reason=sqlite_lock_timeout, mutated=False`).
  2. **`#3` Normalized recovery response semantics:** Every `ok=True` response explicitly populates `mutated` (`bool`), `idempotent_noop` (`bool`), `requires_retry` (`bool`), `pending_op_id`, and `outcome` (`recovered` / `reconciled` / `predecessor_intact_retry` / `unchanged`).
     - Legacy Round 234 migration: 1st call `mutated=True, idempotent_noop=False`; 2nd call `mutated=False, idempotent_noop=True`.
     - Strict 5×2 genuine OS process-exit (`os._exit`) interrupted recovery matrix: **`10/10`** strict passes with exact baseline parity across `ckpt_version`, `ckpt_sha256`, `op_ledger == op_receipt_ledger`, zero duplicate charges, and explicit `idempotent_noop=True` on second recovery (with `requires_retry=True, pending_count=1 -> 0` on `after_mem_replace`/`before_ckpt_replace` and `requires_retry=False, pending_count=0` on the 3 late boundaries).
  3. **`#4` Partial durable mutation reporting:** Recovery mutating at `after_journal` followed by simulated ledger-sync `sqlite_lock_timeout` returns `ok=False, mutated=True, idempotent_noop=False, requires_retry=True, outcome=pending`.

## Open Gates
- Independent native Windows confirmation of `round240_worker.py` (`b0de191a0dfb...`).
- Remaining Round 240 research directions (`#11` true byte-matched adaptive probing on fresh queries with calibration split, `#12/#13/#14` complete SciDocs reconstruction and identical monotone bounded Cornish–Fisher replication).
- Autonomous permanent writes and shared production serving remain in **shadow mode**.
