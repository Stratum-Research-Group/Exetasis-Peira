# Round 215 Research Results (Review Baseline `156722e`)

- **Base commit:** `295ed23bb03ab20a7e736d173538b88f1b10f945`
- **Review baseline:** `156722e` (Round 214 independently reviewed + 15 Round 215 directions)
- **Status:** **Shadow mode maintained** for autonomous permanent writes and shared production serving pending independent Round 216 review.
- **Frozen shared worker:** `round215_worker.py` (`sha256=327e9541854ab189bc07b8cb6fa2279da23d111082180677536777ce22c26c0a`) — frozen before Phase A execution.

## Acknowledged Native Windows Review `156722e` Results

- Verified both Round 214 commits, manifests, scripts, and frozen worker hashes; **60/60** native Windows unit tests; SQLite journal compatibility resolved; **5/5** original operation digest preservation; zero-evidence deferral passed; **1,000/1,000** additional FP64 comparisons passed; `climate-fever` aggregate precision stability confirmed (`832` hits, `30` losses, `ub95=4.8591%` in both FP32 and FP64).

## Phase A — All Three Recovery Fixes `#2–#4`, `#7` (`research_round215_phaseA.py`, `0.063s`)

- **Script:** `research_round215_phaseA.py` (`sha256=bec52aaed66539f9032de2958107aa6bc694c1e6d95ad0c127c8f7750552f002`)
- **Results:** `runs_v3/research_round215_phaseA/results.json` (`sha256=07cc2a4a73d507c6725bd257eb7cc7a3dbc51145011749fe0e58cb18c4ad6f42`, `MANIFEST.sha256: OK`, `all_ok=true`)

| Finding (`156722e`) | Fix in `round215_worker.py` | Verified Phase A Result |
| --- | --- | --- |
| `#4` `value_sha256` digest mismatch (JSON text vs float64 bytes) | `_float64_value_sha256` hashes `np.asarray(target_val, dtype=np.float64).tobytes()` | Exact parity with `v186` writer: `24ceb6d1...` == `24ceb6d1...` (`ok=true`) |
| `#3` Duplicate journal versions masked by `set()` | Returns raw ordered `[int(r[0]) ...]` from `publications`; fails closed on duplicates | `journal=[1, 2]`; injected dup row → **`duplicate_journal_version`** |
| `#2/#7` Premature promotion at `after_mem_replace` (`[1, 1]`) | Never commits a `pending`/`pending_apply` proposal whose `target_rev > cur_v` | `predecessor_intact=true`, `requires_retry=true`, `mutated=false`, **`journal=[1]`** |

## Part 2 — Climate-FEVER Query-Level FP32 vs FP64 Invariance (`research_round215_part2.py`, `79.853s`)

- **Script:** `research_round215_part2.py` (`sha256=82b83ec91a5258a7c980b9b5bfd7fe2bc08a71db643b5b24fd00651e661e9c82`)
- **Results:** `runs_v3/research_round215_part2/results.json` (`sha256=9207e15efe3d71aa20a4751c1fbdebfa98accb08236f584c6185817a14ab10f0`, `MANIFEST.sha256: OK`, `all_ok=true`)
- Across all **`1,535`** queries on seed `103`: **`ao_hit_flips=0`**, **`p9_hit_flips=0`**, **`loss_only_in_fp32=[]`**, **`loss_only_in_fp64=[]`**, **`strict_query_level_invariant=true`** (zero aggregate cancellation).

## Verification & Open Gates

- **Shared worker consistency:** Both Round 215 manifests (`phaseA`, `part2`) report exact `worker_sha256=327e9541854ab189bc07b8cb6fa2279da23d111082180677536777ce22c26c0a`.
- **Unit tests:** `OPENBLAS_NUM_THREADS=2 ~/clutch-venv/bin/python -m unittest test_manifold_v1 test_manifold_v2` → `60/60 OK` (`0.553s`).
- **Open gates:**
  - Native Windows confirmation of `round215_worker.py` (`9d56851`, `part2`) remains open for independent Round 216 review.
  - Autonomous permanent writes and shared production serving remain in **shadow mode**.
