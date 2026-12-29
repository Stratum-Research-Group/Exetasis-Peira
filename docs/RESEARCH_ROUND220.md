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

## Part 2 — `#6`–`#10` Multi-Pending, Recovery Exit, 500 5-Way Verified OS Exits & Continuous Disclosure (`research_round220_part2_durability.py`, `64.305s`)

- **Script:** `research_round220_part2_durability.py` (`sha256=ca47b94f536ef6eba8a4071b628fc0f5eceb13346120dc6bd45867b403a9dc7a`)
- **Results:** `runs_v3/research_round220_part2_durability/results.json` (`sha256=eee4da9a6361d3abbd6ec784d2db6a466bb2c5cab6cf8c7f33bec9daeb53b30e`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Base commit:** `9fd67e08de6b82c5bacf4537763b9307d8731bf0`

| Item | Result | Summary |
| --- | --- | --- |
| `#6` | **`PASS`** | Multi-pending reconciliation (`2`, `4`, `8`, `16` pending ops): `predecessor_intact=true, requires_retry=true, mutated=false` across all 4 counts. |
| `#7` | **`PASS`** | Genuine recovery exit (`exitcode == 137` after canonical `v2` journal row, before sidecar/SQLite commit/intent clear): converges to `[1, 2]`, `rec2_noop=true`, `parity_5way_ok=true`. |
| `#8` | **`500 / 500 PASS`** | 500 genuine OS child exits (`exitcode == 137`) across 5 boundaries with alternating facts (`p_f3=0.55`, `p_f2=0.80`) + **full 5-way durable parity** (`mem.json` + `idx.npz` + journal + proposal + expected value) + **`25 / 25`** competing recovery processes. *(Unowned `after_journal` control verified `0/100` refused before adding durable `op_ledger_json` ownership.)* |
| `#9`/`#10` | **`PASS`** | 64,000-request two-store lifecycle with **NO request-index exclusion**: **`63,997`** served, **`3`** legal transient, **`0`** errors, **`0`** disclosures (`99.9953%`), `7/7` transition combos confirmed, injected revoked-doc control caught. |

## Part 3 — `#11`–`#15` Controls, 7,675-Pair FP64 Audit, Memory Pressure, Serving Economics & Utility Frontier (`research_round220_part3_final.py`, `40.641s`)

- **Script:** `research_round220_part3_final.py` (`sha256=d6319cdca8c71a98ce133a24734db548c63e12ac97be88097dd063b8ec5e3edb`)
- **Results:** `runs_v3/research_round220_part3_final/results.json` (`sha256=862a13dcbfd8a3e21decd213b183dd5d44fec5e3a3ec58e7ee1243d9538ec44c`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Base commit:** `bd5eb6351682d138e1516eadf47966c212ccb23a`

| Item | Result | Summary |
| --- | --- | --- |
| `#11` | **`8 / 8 PASS`** | Independent revision & digest controls (`valid`, `wrong_store`, `wrong_gen`, `wrong_mv`, `bad_sha`, `reordered`, `revoked_leak`, `nonempty_refusal`). |
| `#12` | **`PASS`** | Climate-FEVER ordered-ID audit (`0/7,675`, `max |ΔnDCG@10|=0.0`, `sha256=508263e6...`) + independent `np.lexsort` `57,638`-doc check (`0` mm). |
| `#13` | **`PASS`** | 4 hard memory budgets: `1 B` (`retained=0`, `evictions=12`), `32 MiB`/`96 MiB`/`256 MiB` (`retained=24 MiB`, `hits=6`, `evictions=0`), `lock_retained=0`, `rss_delta_kb=384`. |
| `#14` | **`PASS`** | `57,638` docs (`1,000/1,000`, `0` mm): `p50=3.728ms`, `p95=4.579ms`, `p99=5.159ms`; `100,000` docs (`1,000/1,000`, `0` mm): `p50=6.436ms`, `p95=7.636ms`, `p99=8.221ms`; e2e `query_atomic_coherent_snapshot_v220` (`1,000`, `0` errors): `p50=0.799ms`, `p95=1.053ms`, `p99=1.113ms`. |
| `#15` | **`PASS`** | 4-dataset protected-memory utility frontier (`quora_523k_0_2000`, `quora_523k_2000_4000`, `scidocs_25k`, `climate_fever_50k`) across `w in {0.01..2.0}`. |

## Verification & Open Gates

- **Manifests & frozen worker:** All **3** Round 220 manifests (`phaseA`, `part2_durability`, `part3_final`) pass `sha256sum -c MANIFEST.sha256` and share identical `worker_sha256=e54e318cf1d27a6ecf67f772b5bdb73bf34988a7ee96845387c642a5a95bd3d6`.
- **Unit tests:** `OPENBLAS_NUM_THREADS=2 ~/clutch-venv/bin/python -m unittest test_manifold_v1 test_manifold_v2` → **`60/60 OK`** (`0.534s`, verified in Phase A on the unchanged frozen worker).
- **Round 220 completion:** **15 / 15** Round 220 directions completed and verified on Linux.
- **Open gates:**
  - Independent Round 221 review (including native Windows confirmation of `9fd67e0`, `bd5eb63`, and the Part 3 commit).
  - Autonomous permanent writes and shared production serving remain in **shadow mode**.
