# Round 213 Research Results (Review Baseline `7fc0924`)

- **Base commit:** `e8991d068acb9ce534d0c1f0c57ef7ebe70ef543`
- **Review baseline:** `7fc0924` (Round 212 independently reviewed + 15 Round 213 directions)
- **Status:** **Shadow mode maintained** for autonomous permanent writes and shared production serving pending independent Round 214 review.
- **Frozen shared worker:** `round213_worker.py` (`sha256=ca336f845d37eab1d9ca4ed69852d64c1c0b0327a7f477b501ff4b83ab4917d5`) — frozen before Phase A execution.

## Acknowledged Native Windows Review `7fc0924` Results

- Verified all **3/3** Round 212 commits, manifests, script hashes, and frozen worker hashes; **60/60** native Windows unit tests; pending-intent read blocking passed; original FP64 interior-order defect resolved; **1,000/1,000** additional numerical comparisons passed; cross-store substitution passed; ordinary idempotent replay passed; `climate-fever` utility arithmetic reproduced (**`+21.36%`** relative nDCG@10 gain, `0.27402 → 0.33255`).

## Phase A — Priority Fixes `#2–#6`, `#8` (`research_round213_phaseA.py`, `0.077s`)

- **Script:** `research_round213_phaseA.py` (`sha256=92e2c1ce886cbbedecd62f4e0844966c40322fcb4e6bfba1d4d8944bebba1e69`)
- **Results:** `runs_v3/research_round213_phaseA/results.json` (`sha256=694e011638c7ae300683be2ccd471df513fb0061421e827ba99a7201a036bd9e`, `MANIFEST.sha256: OK`, `all_ok=true`)

| Finding (`7fc0924`) | Fix in `round213_worker.py` | Verified Phase A Result |
| --- | --- | --- |
| `#8` Missing SQLite `ckpt_sha256` skipped validation | `query_coherent_snapshot_v213` mandates non-empty 64-hex `store_meta.ckpt_sha256 == ck_sha` | `good_reason=null`; deleted `ckpt_sha256` → **`missing_or_mismatched_db_ckpt_sha256`** (`comb=[]`) |
| `#2–#4` Missing replay-ledger entry & journal `[2]` across `before_ckpt_meta`, `after_idx_save`, `after_journal` | `recover_and_reconcile_v213` writes sidecar, updates `store_meta`, commits `proposals`, **populates `op_ledger_json`**, and **reconstructs sorted unique `journal`** | All 3 boundaries: `pstat="committed"`, `ledger_has_op=true`, **`journal=[1, 2]`**, `rec2_noop=true`, `served=true` (`ok=true`) |

## Part 2 — Climate-FEVER Complete Per-Seed Counts (`research_round213_part2.py`, `83.751s`)

- **Script:** `research_round213_part2.py` (`sha256=c611853bfc6b514811a6d03ce3b44d7aeef1da8a9ed4b6a3a60a13a7fd8a9ae8`)
- **Results:** `runs_v3/research_round213_part2/results.json` (`sha256=560379bbef0473a9d1332300cba88233c88f26c49cf51e5ef8a4af9c55f4d54a`, `MANIFEST.sha256: OK`, `all_ok=true`)
- Saves full per-seed `(seed, n_act_elig, n_dor_elig, base_ok, act_hits, dor_hits, losses, ub95, act_hit10, dor_hit10, ndcg10)` for all 5 policies across seeds `101..105` — reproducing Round 212's `p9_max_ub95=0.048591` verbatim.

## Verification & Open Gates

- **Shared worker consistency:** Both Round 213 manifests (`phaseA`, `part2`) report exact `worker_sha256=ca336f845d37eab1d9ca4ed69852d64c1c0b0327a7f477b501ff4b83ab4917d5`.
- **Unit tests:** `OPENBLAS_NUM_THREADS=2 ~/clutch-venv/bin/python -m unittest test_manifold_v1 test_manifold_v2` → `60/60 OK` (`0.644s`).
- **Open gates:**
  - Native Windows confirmation of `round213_worker.py` (`7cdd40b`, `part2`) remains open for independent Round 214 review.
  - Autonomous permanent writes and shared production serving remain in **shadow mode**.
