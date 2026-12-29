# Round 219 Research Results (Review Baseline `0034986`)

- **Base commit:** `6f9f0be5a2516929cfed45a0a9475f4e6fbf7083`
- **Review baseline:** `0034986` (Round 218 independently reviewed + 15 Round 219 directions)
- **Status:** **Shadow mode maintained** for autonomous permanent writes and shared production serving pending independent Round 220 review.
- **Frozen shared worker:** `round219_worker.py` (`sha256=72e752a64054d1b932324f673e3ef327019522a4a9a3182bc5b20085e4ee90a9`) — frozen before Phase A execution.

## Acknowledged Native Windows Review `0034986` Results

- Verified all **3** Round 218 commits, manifests, and frozen worker hashes; **60/60** native Windows unit tests; **5/5** genuine writer crash recoveries; different-fact recovery fixed; gens `5, 20, 100` passed; **2/2** disclosure detection; **2/2** genuine interrupted recovery exits; **4/4** generation advances; **99.9938%** Windows availability.

## Phase A — All Five Critical Fixes `#1`–`#5` (`research_round219_phaseA.py`, `0.114s`)

- **Script:** `research_round219_phaseA.py` (`sha256=05fc35dead357dd21e8e8b64d21f7d48bbb90993efcc3acaf0f5d68ef0fec9d6`)
- **Results:** `runs_v3/research_round219_phaseA/results.json` (`sha256=791f58fe09159a444be5b1ed8f96c9a16c2b23c9bb6517d128252c488d12d062`, `MANIFEST.sha256: OK`, `all_ok=true`)

| Finding (`0034986`) | Fix in `round219_worker.py` | Verified Phase A Result |
| --- | --- | --- |
| `#1`/`#2` Missing predecessor journal reconstructed into gen 1 | Refuses empty journal when `cur_v >= 1` (`missing_predecessor_journal`, `mutated=false`); requires durable op-to-generation ownership | Deleted `v1` + pending `p_v2` → `reason="missing_predecessor_journal"`, `journal_after=[]`, `prop_status="pending_apply"` |
| `#3` Pre-recovery read protection | Single-lock `AuthBoundCompactCacheV219.query_atomic_coherent_snapshot_v219` | Served when clean; `incomplete_publication_pending_intent` when pending intent present |
| `#4` Windows checkpoint replacement contention (`WinError 5`) | `replace_checkpoint_atomic_v219` bounded exponential backoff retry on `PermissionError` | 2 transient `PermissionError`s → succeeded (`attempts=3`); persistent → `checkpoint_replace_permission_timeout`, dst unchanged |
| `#5` 6/10 crash-test false positives (`0.00` vs `0.55`, `0.35` vs `0.80`) | `verify_actual_checkpoint_value_v219` loads on-disk `idx.npz` `Y[fact_id]` and verifies agreement across proposal, journal, disk, and expected value | Real `Y[3]=0.55` PASS; stale `0.00` and stale `0.35` both rejected (`actual_checkpoint_value_mismatch`) |

## Verification & Open Gates

- **Unit tests:** `OPENBLAS_NUM_THREADS=2 ~/clutch-venv/bin/python -m unittest test_manifold_v1 test_manifold_v2` → **`60/60 OK`** (`0.532s`).
- **Open gates:**
  - Remaining Round 219 items: **`#6`–`#15`** (multi-pending reconciliation, extended recovery interruption matrix, 500 genuine staged-writer exits, strict transition counters, continuous two-store disclosure accounting, revision/digest verification, 7,675-pair FP64 comparison, worker-cache memory pressure, serving economics, utility frontier).
  - Independent Round 220 review (including native Windows confirmation of `round219_worker.py`).
  - Autonomous permanent writes and shared production serving remain in **shadow mode**.
