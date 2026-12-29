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

## Verification & Open Gates

- **Unit tests:** `OPENBLAS_NUM_THREADS=2 ~/clutch-venv/bin/python -m unittest test_manifold_v1 test_manifold_v2` → **`60/60 OK`** (`0.524s`).
- **Open gates:**
  - Remaining Round 218 items: `#6` (multi-pending `2/4/8/16`), `#7` (crash during recovery boundaries), `#8` (500 genuine process exits with varied facts/revisions), `#10` (continuous disclosure monitoring with zero request-index exclusion), `#12` (dual-channel FP64 verification), `#13`–`#14` (4-budget cache & serving economics), `#15` (complete utility frontier `p=0..10`).
  - Independent Round 219 review (including native Windows confirmation of `round218_worker.py`).
  - Autonomous permanent writes and shared production serving remain in **shadow mode**.
