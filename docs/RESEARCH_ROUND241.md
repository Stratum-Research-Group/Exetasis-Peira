# Research Round 241

- **Review baseline:** `c6f7b0c` (independent native Windows review of Round 240 through `fdb24c2`)
- **Frozen worker:** `round241_worker.py` (`sha256=11382e6224622a511c2ad833f9a53d2ab990756673922fde030115f1f96f68cc`) — **immutable after Phase A**

## Phase A — Journal Deadlines, Pre-Commit Enforcement & Generation-Consistent Responses (`#1`, `#2`, `#4`, `#5`)

- **Script:** `research_round241_phaseA.py`
- **Results:** `runs_v3/research_round241_phaseA/results.json` (`sha256=3d9e45ed40538d435e1573f6e3575c9e04ceba45a25b90faf55994465ab2f6db`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Root-cause fixes in `round241_worker.py`:**
  1. **`#1` Publication journal deadlines:** Replaced bare `sqlite3.connect(pub_p)` inside journal validation and append with `_validate_journal_deadline_v241` and `_write_canonical_journal_row_deadline_v241`, propagating the single absolute `deadline`.
     - `pub.db` `BEGIN EXCLUSIVE` (`350 ms` hold) vs `25 ms` deadline: **`24.7 ms`** (`ok=False, reason=sqlite_lock_timeout, mutated=False`, eliminated `375 ms` overrun).
     - Post-preflight `stg.db` lock (`350 ms` hold) vs `25 ms` deadline: **`25.0 ms`** (`ok=False, reason=sqlite_lock_timeout, mutated=False`).
  2. **`#2` Pre-commit deadline enforcement:** Added `_ensure_before_commit(deadline, stage)` immediately before every `COMMIT` (journal append, recovery commit, receipt sync commit).
     - Expired dirty legacy Round 234 migration rolled back cleanly (`ok=False, reason=sqlite_lock_timeout, mutated=False, ledger_keys_after_rollback=[]`); subsequent uncontended migration succeeded (`mutated=True`, then `idempotent_noop=True`).
  3. **`#4` Generation-consistent responses:** `reconcile_and_isolate_receipts_v241` reads and returns `(ckpt_version, ckpt_sha256)` in the same SQLite transaction.
     - Concurrent advance `gen 2 → gen 3` between recovery and receipt sync returns **`ckpt_version=3`**, `recovered_ckpt_version=2`, `concurrent_advance=True`, matching ledgers `['p0', 'p1', 'p2']`.

## Open Gates
- Independent native Windows confirmation of `round241_worker.py` (`11382e622462...`).
- High-value Round 241 research items next: `#11` tail-constrained adaptive retrieval (capping max probes to tame `p99`), `#14` distribution-adaptive EVT model prediction from embedding geometry.
- Autonomous permanent writes and shared production serving remain in **shadow mode**.
