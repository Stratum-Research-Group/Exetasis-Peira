# Round 223 Research Results (Review Baseline `3fd01b6`)

- **Base commit:** `2b070774276fa0f8f353346da76b779be64cc449`
- **Review baseline:** `3fd01b6` (Round 222 independently reviewed + 15 Round 223 directions)
- **Status:** **Shadow mode maintained** for autonomous permanent writes and shared production serving pending independent Round 224 review.
- **Frozen shared worker:** `round223_worker.py` (`sha256=aa4e4144873b13987105a53e7ac1b0a06932342920e0cf7a9277b25aceb76918`) — frozen before Phase A completion. **DO NOT edit** so all Round 223 manifests share one SHA-256.

## Phase A — All Six Critical Fixes `#1`–`#6` (`research_round223_phaseA.py`, `2.186s`)

- **Script:** `research_round223_phaseA.py` (`sha256=9233201c3acea2aa0b5b26df7d0ca759a79de30ec54749e9ccb9769dac580125`)
- **Results:** `runs_v3/research_round223_phaseA/results.json` (`sha256=35b4fc61bbe2c442c8c0ca7e798b03fbdd1ad30ad204b6622882c495b530ceca`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Unit tests:** `OPENBLAS_NUM_THREADS=2 ~/clutch-venv/bin/python -m unittest test_manifold_v1 test_manifold_v2` → **`60/60 OK`** (`0.657s`)

| Finding (`3fd01b6`) | Fix in `round223_worker.py` | Verified Phase A Result |
| --- | --- | --- |
| `#1` Unintegrated generation binding in actual staged writer | `unified_staged_worker_v223` intercepts `ck_p` replacement and persists `record_op_generation_binding_v223` strictly **before** `os.replace` | **`4 / 4 PASS`** (`gen_2, 5, 20, 100`: zero manual fixture injection; `rec1=true`, `rec2_noop=true`, exact `[1..g]`) |
| `#2` Mutable / non-contiguous generation binding | `record_op_generation_binding_v223` uses `BEGIN IMMEDIATE`, enforces `pred_gen == intended_gen - 1`, refuses rewrites with differing `op_sha`/`ckpt_sha256`, refuses rebinding same `op_id` to another generation | **`PASS`** (`non_contiguous_pred_gen`, `immutable_generation_binding_conflict`, `op_already_bound_to_other_generation`, identical rewrite → `idempotent_noop=true`) |
| `#3` Stale pre-recovery revisions | `AuthBoundCompactCacheV223.query_atomic_coherent_snapshot_v223` checks under the lock for `pending_ckpt_intents` OR `pending`/`pending_apply` proposals before serving | **`PASS`** (`incomplete_publication_pending_proposal`, `ids=[]`; clean committed read passes `validate_response_oracle_v223`) |
| `#4` Bare `os.replace` on Windows (`WinError 5`) | Bounded exponential backoff retry on `PermissionError` integrated directly into `unified_staged_worker_v223` checkpoint replacement | **`PASS`** (transient sharing violation retried & succeeded on `attempts=3`, `ckpt_version=2`) |
| `#5` Unhandled reader mutex deadline | Catches `TimeoutError` from `cross_process_and_local_lock_deadline_v206` and returns normalized empty refusal | **`PASS`** (`ok=false`, `reason="lock_timeout"`, `ids=[]`) |
| `#6` Incomplete response oracle | `validate_response_oracle_v223` enforces strict non-bool/non-float ints, 64-hex `ckpt_sha256`, no duplicate IDs, empty refusals | **`PASS`** (`5 / 5` malformed controls rejected) |

## Next Steps / Open Gates
- Round 223 Part 2 (`#7`–`#15`): multi-pending queue reconciliation, genuine 500 writer exits + cascading recovery on `unified_staged_worker_v223`, write-intensive soak with real restarts, consolidation fidelity frontier (preserving Part 9's honest negative result `medoid=0.38919 < 0.40`), and unrestricted eligible top-10 comparison on BEIR `nq`.
- Independent native Windows confirmation of `round223_worker.py` (especially `#1`–`#5`).
- Autonomous permanent writes and shared production serving remain in **shadow mode**.
