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

## Part 2 — `#3`, `#4`, `#6`–`#10` Atomic Read, `WinError 5` Retry, 500 Real-`after_idx_save` Exits & Continuous Disclosure (`research_round221_part2_durability.py`, `69.109s`)

- **Script:** `research_round221_part2_durability.py` (`sha256=edea79e6e126884803f19c4091180c4757bfc7fc6c4a41324360a326a94f9772`)
- **Results:** `runs_v3/research_round221_part2_durability/results.json` (`sha256=03f64f61648dadca87bbc8f5d6f53165e820ba61fcb5b01104ca5167557d37ce`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Base commit:** `63a9a31a12eecef5c60b0afaf3213ee4a33bcd73`

| Item | Result | Summary |
| --- | --- | --- |
| `#3`/`#4` | **`PASS`** | Single-lock `query_atomic_coherent_snapshot_v221` clean/blocked OK; bounded `PermissionError` (`WinError 5`) retry succeeded (`attempts=3`). |
| `#6` | **`PASS`** | Multi-pending reconciliation (`2`, `4`, `8`, `16` pending ops): `predecessor_intact=true, requires_retry=true, mutated=false` across all 4 counts. |
| `#7` | **`PASS`** | Genuine recovery exit (`exitcode == 137` after canonical `v2` journal row): converges to `[1, 2]`, `rec2_noop=true`, `parity_5way_ok=true`. |
| `#8` | **`500 / 500 PASS`** | 500 genuine OS child exits (`exitcode == 137`) with **real intent-cleared `after_idx_save` state** (`op_ledger_json` unwritten, `pending_op_digests_json` present) + full 5-way durable parity + **`25 / 25`** competing recovery processes. |
| `#9`/`#10` | **`PASS`** | 64,000-request two-store lifecycle with **NO request-index exclusion**: **`63,997`** served, **`3`** legal transient, **`0`** errors, **`0`** disclosures (`99.9953%`), `7/7` transition combos confirmed, injected revoked-doc control caught. |

## Part 3 — `#11`–`#15` Controls, 7,675-Pair FP64 Audit, Memory Pressure, Serving Economics & Utility Frontier (`research_round221_part3_final.py`, `22.156s`)

- **Script:** `research_round221_part3_final.py` (`sha256=690188e97c786c317db77e9876efb091552fe19ef4c9739cece0ae7e0c0c1a1c`)
- **Results:** `runs_v3/research_round221_part3_final/results.json` (`sha256=d2dd84c006c298c2856aba8e2baec72ee62161cfb2e22a825518325a3cea86ef`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Base commit:** `7d225eba20299f390ff91f26428a89f976230414`

| Item | Result | Summary |
| --- | --- | --- |
| `#11` | **`8 / 8 PASS`** | Independent revision & digest controls (`valid`, `wrong_store`, `wrong_gen`, `wrong_mv`, `bad_sha`, `reordered`, `revoked_leak`, `nonempty_refusal`). |
| `#12` | **`PASS`** | Climate-FEVER ordered-ID audit (`0/7,675`, `max |ΔnDCG@10|=0.0`, `sha256=508263e6...`) + independent `np.lexsort` `57,638`-doc check (`0` mm). |
| `#13` | **`PASS`** | 4 hard memory budgets: `1 B` (`retained=0`, `evictions=12`), `32 MiB`/`96 MiB`/`256 MiB` (`retained=24 MiB`, `hits=6`, `evictions=0`), `lock_retained=0`, `rss_delta_kb=384`. |
| `#14` | **`PASS`** | `57,638` docs (`1,000/1,000`, `0` mm): `p50=3.828ms`, `p95=4.741ms`, `p99=5.717ms`; `100,000` docs (`1,000/1,000`, `0` mm): `p50=6.864ms`, `p95=8.010ms`, `p99=10.482ms`; e2e `query_atomic_coherent_snapshot_v221` (`1,000`, `0` errors): `p50=0.834ms`, `p95=1.006ms`, `p99=1.139ms`. |
| `#15` | **`PASS`** | 4-dataset protected-memory utility frontier (`quora_523k_0_2000`, `quora_523k_2000_4000`, `scidocs_25k`, `climate_fever_50k`) across `w in {0.01..2.0}`. |

## Verification & Open Gates

- **Manifests & frozen worker:** All **3** Round 221 manifests (`phaseA`, `part2_durability`, `part3_final`) pass `sha256sum -c MANIFEST.sha256` and share identical `worker_sha256=931d1ad6ff1242147a1e72ed256c3b77bedb9c41cc45c6073030e070e6813ce9`.
- **Unit tests:** `OPENBLAS_NUM_THREADS=2 ~/clutch-venv/bin/python -m unittest test_manifold_v1 test_manifold_v2` → **`60/60 OK`** (`0.570s`, verified in Phase A on the unchanged frozen worker).
- **Round 221 completion:** **15 / 15** Round 221 directions completed and verified on Linux.
- **Open gates:**
  - Independent Round 222 review (including native Windows confirmation of `63a9a31`, `7d225eb`, and the Part 3 commit).
  - Autonomous permanent writes and shared production serving remain in **shadow mode**.
