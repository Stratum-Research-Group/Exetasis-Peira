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

## Part 2 — `#6`–`#10` Multi-Pending, Recovery Exit, 500 Disk-Verified OS Exits & Continuous Disclosure (`research_round219_part2_durability.py`, `64.142s`)

- **Script:** `research_round219_part2_durability.py` (`sha256=9b068142599eee5a0b3b5da2e69e5df92a09d37bdb805fec2a0eb7b456474d18`)
- **Results:** `runs_v3/research_round219_part2_durability/results.json` (`sha256=26fccef4e8db18516efefd67cfbd79183f59a6e812401cd1a439f8e07e110c5c`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Base commit:** `ed17f33e42b59cd2085925d30a8ff438a92d2d89`

| Item | Result | Summary |
| --- | --- | --- |
| `#6` | **`PASS`** | Multi-pending reconciliation (`2`, `4`, `8`, `16` pending ops): `predecessor_intact=true, requires_retry=true, mutated=false` across all 4 counts. |
| `#7` | **`PASS`** | Genuine recovery exit (`exitcode == 137` after canonical `v2` journal row, before sidecar/SQLite commit/intent clear): converges to `[1, 2]`, `rec2_noop=true`, `actual_disk_value_ok=true`. |
| `#8` | **`500 / 500 PASS`** | 500 genuine OS child exits (`exitcode == 137`) across 5 boundaries with alternating facts (`p_f3=0.55`, `p_f2=0.80`) + **actual on-disk `idx.npz` `Y[fact_id]` verification** (`verify_actual_checkpoint_value_v219`) + **`25 / 25`** competing recovery processes. |
| `#9`/`#10` | **`PASS`** | 64,000-request two-store lifecycle with **NO request-index exclusion**: **`63,997`** served, **`3`** legal transient, **`0`** errors, **`0`** disclosures (`99.9953%`), `7/7` transition combos confirmed, injected revoked-doc control caught. |

## Verification & Open Gates

- **Manifests & frozen worker:** Both Round 219 manifests (`phaseA`, `part2_durability`) pass `sha256sum -c MANIFEST.sha256` and share identical `worker_sha256=72e752a64054d1b932324f673e3ef327019522a4a9a3182bc5b20085e4ee90a9`.
- **Unit tests:** `OPENBLAS_NUM_THREADS=2 ~/clutch-venv/bin/python -m unittest test_manifold_v1 test_manifold_v2` → **`60/60 OK`** (`0.532s`, verified in Phase A on the unchanged frozen worker).
- **Open gates:**
  - Remaining Round 219 items: **`#11`–`#15`** (revision/digest verification, 7,675-pair FP64 comparison, worker-cache memory pressure, serving economics, utility frontier).
  - Independent Round 220 review (including native Windows confirmation of `ed17f33` and the Part 2 commit).
  - Autonomous permanent writes and shared production serving remain in **shadow mode**.
