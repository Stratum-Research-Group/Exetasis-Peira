# Round 218 Research Results (Review Baseline `bb07f14`)

- **Base commit:** `2a7c2a3afcad8e626046dfa88ae9fa7a3f9d0204`
- **Review baseline:** `bb07f14` (Round 217 independently reviewed + 15 Round 218 directions)
- **Status:** **Shadow mode maintained** for autonomous permanent writes and shared production serving pending independent Round 219 review.
- **Frozen shared worker:** `round218_worker.py` (`sha256=152165e5fd7e7fbd008d948fbae72056110cdaf52479fb0e8070c200e9b432b8`) — frozen before Phase A completion.

## Phase A — Critical Fixes `#1`–`#5`, `#9`, `#11` (`research_round218_phaseA.py`, `0.486s`)

- **Script:** `research_round218_phaseA.py` (`sha256=792131c82261c9708b43461b1d0c3012f4ac2fac557677d07db526faad76379b`)
- **Results:** `runs_v3/research_round218_phaseA/results.json` (`sha256=8ba8781fd70dee39538f42f225eaa853d22c71e0be819666c39150eac1985f7f`, `MANIFEST.sha256: OK`, `all_ok=true`)

| Item (`bb07f14`) | Fix in `round218_worker.py` | Verified Phase A Result |
| --- | --- | --- |
| `#1` Different-fact recovery regression | Removed `fact_rev` vs `ckpt_version` comparison in recovery; fact 2 at `gen=1` + fact 3 (`rev 0→1`) at `gen=2` at `after_idx_save` | Exact journal `[1, 2]`, `rec2_noop=true`, retries OK, read OK |
| `#2` Independent fact revisions & checkpoint generations | Separated `proposals.target_rev` from `ckpt_version` throughout | **`20/20`** generations across untouched & repeated facts, `0` false errors |
| `#3` Atomic pending-publication read validation | Single-lock `query_atomic_coherent_snapshot_v218` delegates directly to `query_coherent_snapshot_v213` (no nested non-reentrant lock) | Pre-recovery blocked (`incomplete_publication_pending_intent`); post-recovery served cleanly |
| `#4` Predecessor checkpoint classification | Distinguishes intact predecessor, installed checkpoint, and unrelated corruption by `ckpt_version` & `publications` lookup | Intact `v1` + `p_f3` → `predecessor_intact=true, requires_retry=true`; corrupt → `unrelated_checkpoint_corruption` |
| `#5` Independent checkpoint-value verification | `verify_proposal_journal_value_v218` checks exact float64 `value_sha256` across proposal, journal, and expected vector | `0.55` OK; `0.90` discrepancy → `checkpoint_value_mismatch` |
| `#9` Frozen transition schedule enforcement | `validate_transition_schedule_v218` rejects missing, negative, `suc > att`, `att == 0`, and partial failures | **`6 / 6 PASS`** |
| `#11` Complete independent response oracle | `validate_response_oracle_v218` verifies store ID, `gen`, `mv`, ordered IDs, revoked IDs, and empty refusals | **`7 / 7 PASS`** |

## Part 2 — `#6`, `#7`, `#8`, `#10` Durability, 500 Real OS Exits & Continuous Disclosure Monitoring (`research_round218_part2_durability.py`, `61.639s`)

- **Script:** `research_round218_part2_durability.py` (`sha256=1dbcf38bd4e9d6532c70b43826e437f4a54dd1ad2f451334850f22ce3dda8516`)
- **Results:** `runs_v3/research_round218_part2_durability/results.json` (`sha256=98f6cda44ee3be8d6a421a06441c83928d3c243a0d9650d1891fe56414546c17`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Base commit:** `291c99edaf994d5e29e9bd056ceab8d834dccb09`

| Item | Result | Summary |
| --- | --- | --- |
| `#6` | **`PASS`** | Multi-pending reconciliation (`2`, `4`, `8`, `16` pending ops across overlapping & independent facts): `predecessor_intact=true, requires_retry=true, mutated=false` across all 4 counts. |
| `#7` | **`PASS`** | Crash during recovery (after canonical `v2` journal row, before sidecar/SQLite commit/intent clear): converges to `[1, 2]`, `rec2_noop=true`, `value_ok=true`. |
| `#8` | **`500 / 500 PASS`** | 500 genuine OS child exits (`exitcode == 137`) across 5 boundaries with alternating facts (`p_f3` rev `0→1`, `p_f2` rev `1→2`) + exact `verify_proposal_journal_value_v218` + **`25 / 25`** competing recovery processes. |
| `#10` | **`PASS`** | Continuous authorization & disclosure monitoring across 64,000 requests with **NO request-index exclusion**: **`63,997`** served, **`3`** legal transient, **`0`** errors, **`0`** disclosures (`99.9953%`), `7/7` transition combos confirmed, injected revoked-doc control caught (`revoked_document_disclosed`). |

## Verification & Open Gates

- **Manifests & frozen worker:** Both Round 218 manifests (`phaseA`, `part2_durability`) pass `sha256sum -c MANIFEST.sha256` and share identical `worker_sha256=152165e5fd7e7fbd008d948fbae72056110cdaf52479fb0e8070c200e9b432b8`.
- **Unit tests:** `OPENBLAS_NUM_THREADS=2 ~/clutch-venv/bin/python -m unittest test_manifold_v1 test_manifold_v2` → **`60/60 OK`** (`0.524s`, verified in Phase A on the unchanged frozen worker).
- **Open gates:**
  - Remaining Round 218 items: `#12` (dual-channel FP64 ranking verification), `#13`–`#14` (4-budget cache & serving economics), `#15` (complete utility frontier `p=0..10`).
  - Independent Round 219 review (including native Windows confirmation of `291c99e` and the Part 2 commit).
  - Autonomous permanent writes and shared production serving remain in **shadow mode**.
