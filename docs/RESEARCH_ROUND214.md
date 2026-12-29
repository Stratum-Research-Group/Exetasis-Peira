# Round 214 Research Results (Review Baseline `538eff3`)

- **Base commit:** `99d175ed0bdde07091fa7cc2c8cd41c3626276e9`
- **Review baseline:** `538eff3` (Round 213 independently reviewed + 15 Round 214 directions)
- **Status:** **Shadow mode maintained** for autonomous permanent writes and shared production serving pending independent Round 215 review.
- **Frozen shared worker:** `round214_worker.py` (`sha256=edd9c63c8f09a513bcd3537db83586e2bc92f491e9a75fe65305e4f5bbb085a2`) — frozen before Phase A execution.

## Acknowledged Native Windows Review `538eff3` Results

- Verified both Round 213 commits, manifests, scripts, and frozen worker hashes; **60/60** native Windows unit tests; mandatory SQLite digest validation resolved; missing/empty digest refusal passed; numerical ordering defect passed (**`1,000/1,000`** comparisons); **25/25** `climate-fever` Clopper-Pearson bounds independently reproduced (**IUT `p=0.0340263`**, **`max_ub95=4.859131%`**, **`ΔU=+0.01289688`**).

## Phase A — All Three Recovery Root Causes Fixed (`research_round214_phaseA.py`, `0.099s`)

- **Script:** `research_round214_phaseA.py` (`sha256=f8f43a83dc88960c8a99a1c304e22b9c56576553ff66112ba96beff663afdbd1`)
- **Results:** `runs_v3/research_round214_phaseA/results.json` (`sha256=8407c726400d4ecb85c72f8d60fa8f47fd1bdaa73e4b9e0a81027c7690dd74e4`, `MANIFEST.sha256: OK`, `all_ok=true`)

| Root Cause (`538eff3`) | Fix in `round214_worker.py` | Verified Phase A Result |
| --- | --- | --- |
| Journal mismatch (`UnicodeDecodeError` on real SQLite `pub.db`) | `_reconstruct_journal_v214` checks SQLite header magic bytes `b"SQLite format 3\x00"` and reconstructs missing chained-hash rows directly in `publications` | `before_ckpt_meta`, `after_idx_save`, `after_journal`: **`sqlite_journal=[1, 2]`**, zero `UnicodeDecodeError` |
| Synthetic `op_sha` causing `idempotency_conflict` on retry | `unified_staged_worker_v214` persists exact original `_op_digest` in `store_meta.pending_op_digests_json` **before** calling `v186`; recovery promotes that exact digest into `op_ledger_json` | All 3 boundaries: **`retry_idempotent_replay=true`**, `mutated=false` |
| Incomplete `pending_apply` proposal reconciliation without `last_op_id` | Queries `proposals WHERE status IN ('pending', 'pending_apply')` directly when `pending_ckpt_intents` is empty | All 3 boundaries: `pstat="committed"`, `served=true`, `ok=true` |

## Part 2 — Climate-FEVER Seed `103` FP32 vs FP64 Boundary Audit (`research_round214_part2.py`, `79.752s`)

- **Script:** `research_round214_part2.py` (`sha256=d5b0e2e9d5b6208b4ba994354fd790ff74b5aee29b49f5036d3466c9bf4ec686`)
- **Results:** `runs_v3/research_round214_part2/results.json` (`sha256=0a987331636f49b0edd96cca5037a831130a3c8dda403e8c082c774107734af6`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **FP32:** `base_ok=832`, **`losses=30`**, **`ub95=0.048591`**, `pass_5pct=true`.
- **FP64:** `base_ok=832`, **`losses=30`**, **`ub95=0.048591`**, `pass_5pct=true`.
- **`loss_delta_fp64_minus_fp32=0`**, **`precision_invariant=true`** — exact FP64 scoring confirms zero boundary flips toward the `32`-loss (`5.1319%`) reversal threshold.

## Verification & Open Gates

- **Shared worker consistency:** Both Round 214 manifests (`phaseA`, `part2`) report exact `worker_sha256=edd9c63c8f09a513bcd3537db83586e2bc92f491e9a75fe65305e4f5bbb085a2`.
- **Unit tests:** `OPENBLAS_NUM_THREADS=2 ~/clutch-venv/bin/python -m unittest test_manifold_v1 test_manifold_v2` → `60/60 OK` (`0.563s`).
- **Open gates:**
  - Native Windows confirmation of `round214_worker.py` (`3155104`, `part2`) remains open for independent Round 215 review.
  - Autonomous permanent writes and shared production serving remain in **shadow mode**.
