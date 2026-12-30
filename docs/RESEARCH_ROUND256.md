# Research Round 256

- **Review baseline:** `00f3849` (independent Windows review)
- **Frozen workers (all untouched):**
  - `round241_worker.py` (`sha256=11382e6224622a511c2ad833f9a53d2ab990756673922fde030115f1f96f68cc`)
  - `round255_worker.py` (`sha256=0ab955c34027be78a75dd5b862b5d0b66c1f3f6e2561a76206bc503654f8446f`)

## Phase A — Unified `round255_worker.py` End-to-End Crash + Recovery + Deadline Gate (`research_round256_phaseA_v255_end_to_end.py`)

- **Script:** `research_round256_phaseA_v255_end_to_end.py`
- **Results:** `runs_v3/research_round256_phaseA_v255_end_to_end/results.json` (`MANIFEST.sha256: OK`, `all_ok=true`, `elapsed_s=0.714`)
- **Verified directly against `round255_worker.py`:**
  - `p1` post-`COMMIT` crash (`pub.db` exit `77`) → competing writer `p2` blocked fail-closed (`pending_recovery_required`, `committed=False`, `mutated=False`).
  - Recovery #1 post-`COMMIT` crash (`stg.db` exit `78`) → clean recovery reconciles `p1`.
  - `p2` post-`COMMIT` crash (`pub.db` exit `80`) → recovery #2 post-`COMMIT` crash (`stg.db` exit `81`) → clean recovery reconciles `p2` → idempotent replay (`idempotent_noop=True`).
  - Independent serial-history reconstruction (`_validate_storage_v252`, 100% pre-write derived expectations): **`ok=True, reasons=[]`**; both negative controls (receipt gen `99`, deleted `p2` proposal) rejected.
  - Post-recovery competing `DELETE`-mode writer on `stg.db` (`50 ms` budget): `ok=True`, `sqlite_lock_timeout`, **`50.126 ms`**.

## Open Gates
- Independent native Windows verification covering Round 254 (`bc8be3a..8c0586a`), Round 255 (`a2af774..7ef608e`), and Round 256 Phase A.
- Autonomous permanent writes and shared production serving remain in **shadow mode**.
