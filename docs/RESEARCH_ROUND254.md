# Research Round 254

- **Review baseline:** `2844ff1` (independent Windows review of Round 252)
- **Frozen prior worker:** `round241_worker.py` (`sha256=11382e6224622a511c2ad833f9a53d2ab990756673922fde030115f1f96f68cc`) — untouched
- **New versioned worker:** `round254_worker.py` (`sha256=074d0f3c85e33405bd1b3748ee13d52411a5dc5cfcc59753b31990a03b533db9`)

## Phase A — Bounded Monotonic SQLite Transaction Worker (`#6–#7`, `research_round254_phaseA_deadline_worker.py`)

- **Script:** `research_round254_phaseA_deadline_worker.py`
- **Results:** `runs_v3/research_round254_phaseA_deadline_worker/results.json` (`sha256=f7627b3dd688e888e8efec69ce41066f2117a5c33707a99737245e54e7bc7de5`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Implementation:** `bounded_sqlite_tx_v254` and `unified_staged_worker_v254` enforce `timeout=0.0`, `PRAGMA busy_timeout=0`, and a single monotonic remaining-time retry loop (`min(0.002, rem)`) across `BEGIN IMMEDIATE`, statement execution, and `COMMIT` retries, with non-mutating write admission probing on `led.db`, `stg.db`, and `pub.db` before entering `unified_staged_worker_v241`.
- **Linux results (`sqlite=3.55.0`):**
  - 48-trial matrix (`{25, 50, 100, 200} ms × {DELETE, WAL} × {reader, writer} × 3`): **`12` `timely_commit`, `36` `timely_timeout`, `0` `late_commit`, `0` `late_timeout`**.
  - Live `unified_staged_worker_v254`: `clean_commit_ok=True`, `idempotent_replay_ok=True`, `contended_pub_timeout_ok=True` (**`25.06 ms`** against `25.0 ms` budget, `mutated=False`).

## Open Gates
- Independent native Windows verification of `round254_worker.py` (`48`-trial matrix & live contended `COMMIT` test) plus `#8–#9` (repeated post-`COMMIT` interruption).
- Autonomous permanent writes and shared production serving remain in **shadow mode**.
