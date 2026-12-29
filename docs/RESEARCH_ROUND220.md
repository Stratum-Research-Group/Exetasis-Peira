# Round 220 Research Results (Review Baseline `a0c1202`)

- **Base commit:** `1c517a3591928caf52eed0b6722c394438fea4fe`
- **Review baseline:** `a0c1202` (Round 219 independently reviewed + 15 Round 220 directions)
- **Status:** **Shadow mode maintained** for autonomous permanent writes and shared production serving pending independent Round 221 review.
- **Frozen shared worker:** `round220_worker.py` (`sha256=e54e318cf1d27a6ecf67f772b5bdb73bf34988a7ee96845387c642a5a95bd3d6`) — frozen before Phase A execution.

## Acknowledged Native Windows Review `a0c1202` Results

- Verified all **3** Round 219 commits, manifests, and frozen worker hashes; **60/60** native Windows unit tests; **5/5** genuine staged-writer crash recoveries; **2/2** interrupted recovery exits; gens `5, 20, 100` passed; original missing gen-1 journal fixed; **10/10** actual disk checkpoint values; standalone Windows replacement helper passed; **2/2** disclosure detection; **99.9906%** Windows availability.

## Phase A — All Five Critical Fixes `#1`–`#5` (`research_round220_phaseA.py`, `0.509s`)

- **Script:** `research_round220_phaseA.py` (`sha256=bc0b47e16a400f086b631a3e0ef9d08d34875902b6b77a577d29dffb0d3a7570`)
- **Results:** `runs_v3/research_round220_phaseA/results.json` (`sha256=0eee57b11fe60c503d15f8fb8aa06190d2f51e5bda3e67ad523a1b94ad891311`, `MANIFEST.sha256: OK`, `all_ok=true`)

| Finding (`a0c1202`) | Fix in `round220_worker.py` | Verified Phase A Result |
| --- | --- | --- |
| `#1`/`#2` Missing journal at gens `2, 5, 20` stolen by `p1` | Removed `or cur_v >= 2` loophole in `recover_and_reconcile_v220`; requires exact `op_ledger_json[op_s]["ckpt_version"] == cur_v` | **`4 / 4` refused** (`gen_1`: `missing_predecessor_journal`; `gen_2, 5, 20`: `missing_journal_generation_owner`; `stolen=false`, `mutated=false`) |
| `#3` Pending-proposal atomic read protection | Single-lock `AuthBoundCompactCacheV220.query_atomic_coherent_snapshot_v220` | Clean read served; pending intent blocked (`incomplete_publication_pending_intent`) |
| `#4` Windows checkpoint replacement (`WinError 5`) | `replace_checkpoint_atomic_v219` bounded exponential backoff retry on `PermissionError` | 2 transient `PermissionError`s → succeeded (`attempts=3`) |
| `#5` Stale persisted `mem.json` (`0.00` vs `0.55`, `0.35` vs `0.80`) | `verify_all_durable_parity_v220` verifies **all 5** representations: proposal, journal, on-disk `idx.npz`, persisted `mem.json`, and expected value | Real `f3=0.55`, `f2=0.80` PASS; stale `mem.json` → `persisted_memory_value_mismatch` (`2/2`); stale `idx.npz` → `actual_checkpoint_value_mismatch` |

## Verification & Open Gates

- **Unit tests:** `OPENBLAS_NUM_THREADS=2 ~/clutch-venv/bin/python -m unittest test_manifold_v1 test_manifold_v2` → **`60/60 OK`** (`0.534s`).
- **Open gates:**
  - Remaining Round 220 items: **`#6`–`#15`**.
  - Independent Round 221 review (including native Windows confirmation of `round220_worker.py`).
  - Autonomous permanent writes and shared production serving remain in **shadow mode**.
