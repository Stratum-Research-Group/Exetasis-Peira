# Round 217 Research Results (Review Baseline `f914b75`)

- **Base commit:** `30d70ddc19fb096c5dc11d7a51f4752951516279`
- **Review baseline:** `f914b75` (Round 216 independently reviewed + 15 Round 217 directions)
- **Status:** **Shadow mode maintained** for autonomous permanent writes and shared production serving pending independent Round 218 review.
- **Frozen shared worker:** `round217_worker.py` (`sha256=1037702a2d5964e538adb425ef891e22e0ca7b49c66654f7ea1cbc22002ac189`) — frozen before Phase A execution.

## Acknowledged Native Windows Review `f914b75` Results

- Verified all **6** Round 216 commits, **6** manifests, and frozen worker hash; **60/60** native Windows unit tests; **5/5** real Windows crash recoveries after retries; **5/5** strict journal replay after retries; **8** competing recovery processes (`1` recovery, `7` no-ops); **8/8** duplicate-journal refusal.

## Phase A — Critical Fixes `#1`, `#2`, `#3`, `#4`, `#8`/`#9` (`research_round217_phaseA.py`, `0.1s`)

- **Script:** `research_round217_phaseA.py` (`sha256=9de39f7628d8f44f8bf2a13bf6afd48d2b5b90294ec73aab7d16abc8cf98fc8b`)
- **Results:** `runs_v3/research_round217_phaseA/results.json` (`sha256=5f7c5893d62b86a2630f36a518b92ba5a41682380951b579d456a5eb57af2711`, `MANIFEST.sha256: OK`, `all_ok=true`)

| Finding (`f914b75`) | Fix in `round217_worker.py` | Verified Phase A Result |
| --- | --- | --- |
| `#1` Stale revision before recovery | `AuthBoundCompactCacheV217.query_coherent_snapshot_v217` refuses closed when any `pending`/`pending_apply` proposal targets `target_rev <= ckpt_version` | `reason="incomplete_publication_pending_proposal"`, `comb=[]` (`ok=true`) |
| `#2` Missing journal prefix accepted | `_validate_journal_before_mutate_v217` enforces unbroken contiguous `[1..k]` strictly before any mutation | Deleted `v1` (`[2]` left) → `reason="missing_journal_prefix"`, `mutated=false`, `db_ver=2`, `meta_ver=2` |
| `#3` SQL/JSON publication disagreement accepted | Row-by-row parity between SQL columns and `record_json` + full `prev_event_hash` / `value_sha256` / `event_hash` chain check strictly before any mutation | Tampered SQL `payload_hash` → `sql_json_mismatch`; broken `prev_event_hash` → `journal_chain_corrupt` (`mutated=false`) |
| `#4` Predecessor checkpoint classification | Requires SQLite `store_meta`, sidecar `.meta.json`, disk bytes, and contiguous journal to all agree on `cur_v` | Intact `v1` + `target_rev=2` → `predecessor_intact=true`, `requires_retry=true`, `mutated=false` |
| `#8`/`#9` Zero-service & failed gen advances passed | `validate_lifecycle_availability_v217` rejects `served==0`, bad accounting, low availability, errors, disclosures, and `gen_succeeded < gen_attempted` | `0/64,000` → `zero_served`; `0/4` gens → `failed_generation_advance`; `63,996/64,000` + `4/4` gens → `ok=true` |

## Part 2 — `#5`, `#6`, `#10` Multi-Pending, Recovery Crash & 64k Lifecycle (`research_round217_part2_lifecycle.py`, `58.828s`)

- **Script:** `research_round217_part2_lifecycle.py` (`sha256=afe611839e42667b1a1022cca34f923f65cee24a08871929d2389f6329d24a0c`)
- **Results:** `runs_v3/research_round217_part2_lifecycle/results.json` (`sha256=0de7a6f7ea04a485130d57bbf8bb0c207add435fcf7212eda89189d31e267d3b`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Base commit:** `12c2effcbd06562da13d35c395c95d429117284c`

| Item | Result | Summary |
| --- | --- | --- |
| `#5` | **`PASS`** | Two pending proposals (`p_v2` matching intent at `v2`, future `p_v3` at `v3`): recovery commits `p_v2` (`[1, 2]`), leaves `p_v3` as `pending_apply` with `predecessor_intact=true` on call #2. |
| `#6` | **`PASS`** | Crash during recovery (after canonical `v2` journal write, before sidecar/store_meta/intent clear): call #1 completes cleanly (`ckpt_version=2`), call #2 is `idempotent_noop=true, mutated=false`, exact journal `[1, 2]`. |
| `#10` | **`PASS`** | 64,000-request two-store lifecycle across all 7 transition combos (`G`, `M`, `A`, `G+M`, `G+A`, `M+A`, `G+M+A`): **`63,998`** served, **`2`** legal transient refusals, **`0`** errors, **`0`** disclosures, **`4/4`** generation advances (`99.9969%` availability). |

## Part 3 — `#11`–`#15` Oracle Controls, Full-Sort FP64 Ref, Cache Economics & Utility Frontier (`research_round217_part3_econ_oracle.py`, `19.812s`)

- **Script:** `research_round217_part3_econ_oracle.py` (`sha256=0eb2ff8314959fb6557fe6f391f74e324e9b3bde79ae3491fb53b905886a7b85`)
- **Results:** `runs_v3/research_round217_part3_econ_oracle/results.json` (`sha256=5469364a09377ac0c43285cfd9765122e432800cd8cce7eaa7cfdcfad8f15cc1`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Base commit:** `38fb535edcf505c0bb750a47f3b3a355645bf462`

| Item | Result | Summary |
| --- | --- | --- |
| `#11` | **`8 / 8 PASS`** | Live-response schema & lifecycle oracle controls (`valid_baseline`, `bool_gen`, `float_mv`, `bad_sha`, `blank_store`, `dup_id`, `zero_served`, `failed_gen`). |
| `#12` | **`PASS`** | Independent full-sort FP64 reference (`np.lexsort`) vs `rerank_selective_fp64_v203` on 100 real MiniLM queries at `57,638` docs: **`0` mismatches**. |
| `#13` | **`PASS`** | Weak-ref lock table reclamation across `1,000` lifetimes: **`retained=0`** (`rss_delta_kb=384`). |
| `#14` | **`PASS`** | `57,638` docs (`1,000/1,000`, `0` mm): `p50=3.724ms`, `p95=4.465ms`, `p99=4.795ms`; `100,000` docs (`1,000/1,000`, `0` mm): `p50=7.996ms`, `p95=8.902ms`, `p99=9.657ms`; e2e `query_coherent_snapshot_v217` (`1,000`, `0` errors): `p50=0.930ms`, `p95=1.333ms`, `p99=1.451ms`. |
| `#15` | **`PASS`** | 4-dataset protected-memory utility frontier (`quora_523k_0_2000`, `quora_523k_2000_4000`, `scidocs_25k`, `climate_fever_50k`) across `w in {0.01..2.0}` (`max_ub95 <= 0.05`, `mean_dormant_hit10 >= 0.20`). |

## Part 4 — `#7` 500 Genuine OS Child-Process Exits (`os._exit(137)`) + Competing Recovery (`research_round217_part4_500_exits.py`, `9.673s`)

- **Script:** `research_round217_part4_500_exits.py` (`sha256=ab91134f4c8f869ed6fd6e1c460bd355eeec2c16e5b226f6e5e4dc6d19340591`)
- **Results:** `runs_v3/research_round217_part4_500_exits/results.json` (`sha256=63a46087125a034da80a2564dd496f263e2950aaab41d3aad17822fdc367057e`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Base commit:** `9fa30bedf601a45035d0793701a862ca40d9d593`

| Boundary | Trials | `exitcode == 137` | Passed |
| --- | --- | --- | --- |
| `after_mem_replace` | `100` | `100` | **`100`** |
| `before_ckpt_replace` | `100` | `100` | **`100`** |
| `before_ckpt_meta` | `100` | `100` | **`100`** |
| `after_idx_save` | `100` | `100` | **`100`** |
| `after_journal` | `100` | `100` | **`100`** |
| **Total** | **`500`** | **`500 / 500`** | **`500 / 500`** |

- **Competing recovery processes:** **`25 / 25`** (5 per boundary) exited cleanly with `0` rollbacks, contiguous `[1, 2]` journal, SQL/JSON parity, and valid post-recovery coherent reads.

## Verification & Open Gates

- **Manifests & frozen worker:** All **4** Round 217 manifests (`phaseA`, `part2_lifecycle`, `part3_econ_oracle`, `part4_500_exits`) pass `sha256sum -c MANIFEST.sha256` and share identical `worker_sha256=1037702a2d5964e538adb425ef891e22e0ca7b49c66654f7ea1cbc22002ac189`.
- **Unit tests:** `OPENBLAS_NUM_THREADS=2 ~/clutch-venv/bin/python -m unittest test_manifold_v1 test_manifold_v2` → **`60/60 OK`** (`0.521s`, verified in Phase A on the unchanged frozen worker).
- **Round 217 completion:** **15 / 15** Round 217 directions are now completed and verified on Linux.
- **Open gates:**
  - Independent Round 218 review (including native Windows confirmation of `12c2eff`, `38fb535`, `9fa30be`, and the Part 4 commit).
  - Autonomous permanent writes and shared production serving remain in **shadow mode**.
