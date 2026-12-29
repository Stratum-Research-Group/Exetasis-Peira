# Round 221 Research Results (Review Baseline `792ad38`)

- **Base commit:** `48f1160c495c0a00a878c47b46f739539be587dc`
- **Review baseline:** `792ad38` (Round 220 independently reviewed + 15 Round 221 directions)
- **Status:** **Shadow mode maintained** for autonomous permanent writes and shared production serving pending independent Round 222 review.
- **Frozen shared worker:** `round221_worker.py` (`sha256=931d1ad6ff1242147a1e72ed256c3b77bedb9c41cc45c6073030e070e6813ce9`) — frozen before Phase A completion.

## Acknowledged Native Windows Review `792ad38` Results

- Verified all **3** Round 220 commits, manifests, and frozen worker hashes; **60/60** native Windows unit tests; **4/4** missing predecessor protection (up from `1/4`); **10/10** sampled checkpoint & memory agreement (up from `4/10`); **2/2** recovery interruption; concurrent recovery passed; **99.9922%** Windows availability; **2/2** disclosure detection.

## Phase A — Both Critical Findings `#1`/`#2` & `#5` (`research_round221_phaseA.py`)

- **Script:** `research_round221_phaseA.py`
- **Results:** `runs_v3/research_round221_phaseA/results.json` (`sha256=fbe5bfc765f275136c21333b896ada3400f9df304ff73e9b2c13ac9921d60710`, `MANIFEST.sha256: OK`, `all_ok=true`)

| Finding (`792ad38`) | Fix in `round221_worker.py` | Verified Phase A Result |
| --- | --- | --- |
| `#1`/`#2` Legitimate `after_idx_save` blocked at gens `2, 5, 20, 100` | Accepts exact `op_ledger_json[op_s]["ckpt_version"] == cur_v` **OR** verified `op_s in pending_op_digests_json` (`len(prows) == 1`, `cur_v >= 2`) after passing full disk/mem parity check | **`4 / 4 PASS`** (`gen_2, 5, 20, 100`: exact `[1..g]`, `rec2_noop=true`, 5-way parity OK) |
| `#1`/`#2` Cross-gen theft regression guard | Unowned `p_stolen` (in neither ledger nor `pending_op_digests_json`) still fails closed | **`4 / 4` refused** (`gen_1`: `missing_predecessor_journal`; `gen_2, 5, 20`: `missing_journal_generation_owner`; `mutated=false`) |
| `#5` Recovery acknowledged stale `mem.json` (`0.00` vs ckpt `0.40`) | `_check_disk_and_mem_before_commit` runs **strictly before** any journal, sidecar, ledger, proposal, or intent mutation | **`reason="durable_parity_mismatch_before_commit"`**, `detail="persisted_memory_mismatch"`, `mutated=false`, `prop_status="pending_apply"`, `intents_left=1` |

## Verification & Open Gates

- **Unit tests:** `OPENBLAS_NUM_THREADS=2 ~/clutch-venv/bin/python -m unittest test_manifold_v1 test_manifold_v2` → **`60/60 OK`** (`0.570s`).
- **Open gates:**
  - Remaining Round 221 items: **`#3`–`#4`**, **`#6`–`#15`**.
  - Independent Round 222 review (including native Windows confirmation of `round221_worker.py`).
  - Autonomous permanent writes and shared production serving remain in **shadow mode**.
