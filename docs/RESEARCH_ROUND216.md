# Round 216 Research Results (Review Baseline `146c86a`)

- **Base commit:** `199e8defd2191f46a7f9fc8d9ddf48ffbc8e9d39`
- **Review baseline:** `146c86a` (Round 215 independently reviewed + 15 Round 216 directions)
- **Status:** **Shadow mode maintained** for autonomous permanent writes and shared production serving pending independent Round 217 review.
- **Frozen shared worker:** `round216_worker.py` (`sha256=23cf91aba447c6301f3d07f394041df5288927dc7fc02036d8fd8b4abdcd5869`) — frozen before Phase A execution.

## Acknowledged Native Windows Review `146c86a` Results

- Verified all **3** Round 215 commits, **4** manifests, scripts, and frozen worker hashes; **60/60** native Windows unit tests; float64 value digest resolved; duplicate-version detection resolved; **5/5** final checkpoint consistency; **5/5** post-retry retrieval; 8-process recovery coordination (`1` recovery, `7` no-ops); **`7,675/7,675`** `climate-fever` query-level outcome stability.

## Phase A — All Three Critical Fixes `#2`, `#5`, `#6` (`research_round216_phaseA.py`, `0.045s`)

- **Script:** `research_round216_phaseA.py` (`sha256=13e2fff6af8d7ed394a3e78d00e6340af8fa408cc113209d7647e0fee6f9071e`)
- **Results:** `runs_v3/research_round216_phaseA/results.json` (`sha256=3334a446dec9e241b5275cfee9f6ae42e0c1753ff178ba445752eaa963f8a076`, `MANIFEST.sha256: OK`, `all_ok=true`)

| Finding (`146c86a`) | Fix in `round216_worker.py` | Verified Phase A Result |
| --- | --- | --- |
| `#2` `event_hash` mismatch | `canonical_event_record_v216` matches `round160_worker.py:611-631` bit-for-bit (`ev_body` excludes `committed_value`/`event_hash`; default `json.dumps` separators) | `65ea47f6... == 65ea47f6...` (`ok=true`) |
| `#5` Recovery without journal arg | `recover_and_reconcile_v216` fails closed when `journal_p is None` or not a valid SQLite file | `reason="missing_authoritative_journal"`, `mutated=false` |
| `#6` Mutation during rejected recovery (`db=2, meta=3`) | `_validate_journal_before_mutate` runs **strictly before** any sidecar or SQLite mutation | Duplicate version rejected: `db_ver=1`, **`meta_ver=1`**, `mutated=false` |

## Part 2 — `#14` Climate-FEVER Exact Ordered-ID, Dormant-Hit & nDCG@10 Precision Audit (`research_round216_part2_ordered_audit.py`, `105.952s`)

- **Script:** `research_round216_part2_ordered_audit.py` (`sha256=356ff3c4c0431e9ad6970524e38777a164ef484a022cd2af7377e7c55181bb32`)
- **Results:** `runs_v3/research_round216_part2_ordered_audit/results.json` (`sha256=508263e66edcf05a206607bad01924e396fc57ed216aac6301b1dc3c991a5760`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Base commit:** `ca5bb9440f6c670b9a904f78aff523f08e0e7f4b` (`encode_s=54.07s`, `elapsed_s=105.952s`)

| Metric (FP32 vs exact FP64 across `5` seeds `101..105`, `1,535` queries) | Result |
| --- | --- |
| Total query–seed pairs | `7,675` |
| Exact ordered-ID mismatches | **`0 / 7,675`** (`0` per seed) |
| Set-ID mismatches | **`0 / 7,675`** (`0` per seed) |
| Dormant-hit mismatches | **`0 / 7,675`** (`0` per seed) |
| Max `|ΔnDCG@10|` | **`0.0`** (`0.0` per seed) |

## Part 3 — `#1`, `#3`, `#4`, `#7`, `#8`, `#9` Recovery & Replay Matrix (`research_round216_part3_recovery_matrix.py`, `0.276s`)

- **Script:** `research_round216_part3_recovery_matrix.py` (`sha256=6e788b45bebed4d327f9912e183772cff7ceccb3d03a964d3034c77731d76c01`)
- **Results:** `runs_v3/research_round216_part3_recovery/results.json` (`sha256=6cc37c3b69ea597565e6b5a18792187600142a892e291bce9006dbd856284c20`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Base commit:** `a30f6fc0ed135c0dc31b02ec7a76562b0fc44b36`

| Item | Test | Result |
| --- | --- | --- |
| `#1` | Five-boundary strict terminal replay (`after_mem_replace`, `before_ckpt_replace`, `before_ckpt_meta`, `after_idx_save`, `after_journal`; no dedup, full `event_hash` + `value_sha256` chain, `[1, 2]`, `db_ver=meta_ver=2`, `intents_left=0`, post-read schema OK) | **`5 / 5 PASS`** |
| `#3` | Journal controls (`missing_journal`, `non_sqlite_journal`, conflicting `idempotency_key` at target version `2` leaving `db_ver=1, meta_ver=1`) | **`3 / 3 PASS`** |
| `#4` | Independent fact-revision vs checkpoint-generation tracking (`fact_id=3`, `prev_rev=0`, `next_rev=1`, `ver=3`) | **`PASS`** |
| `#7` | Unrelated checkpoint corruption rejected with `mutated=false` (with and without pending intent) | **`PASS`** |
| `#8` | Intact predecessor classification (`after_mem_replace`: `predecessor_intact=true`, `requires_retry=true`, `mutated=false`, journal `[1]`) | **`PASS`** |
| `#9` | Pre-recovery publication visibility (`incomplete_publication_pending_intent` before recovery; served cleanly after) | **`PASS`** |

## Part 4 — `#10` 500 Interrupted-Publication & Recovery Trials (`research_round216_part4_500_crashes.py`, `7.305s`)

- **Script:** `research_round216_part4_500_crashes.py` (`sha256=4fc1e7b9538fee761b873c0deca91dbe424c149e620d188486e710437ecb69ac`)
- **Results:** `runs_v3/research_round216_part4_500_crashes/results.json` (`sha256=056941829331622ded055c5f1afb986647060da05798b04cb8ebd73b88d2524c`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Base commit:** `28f914c46400efdb1b774ba39609751dfa369055`

| Boundary | Trials | Passed | Strict Replay OK | Pre-recovery Blocked |
| --- | --- | --- | --- | --- |
| `after_mem_replace` | `100` | **`100`** | `100` | n/a |
| `before_ckpt_replace` | `100` | **`100`** | `100` | n/a |
| `before_ckpt_meta` | `100` | **`100`** | `100` | `100` |
| `after_idx_save` | `100` | **`100`** | `100` | `100` |
| `after_journal` | `100` | **`100`** | `100` | n/a |
| **Total** | **`500`** | **`500 / 500`** | **`500 / 500`** | **`200 / 200`** |

## Part 5 — `#11` Response Schema Controls & `#12` Seven-Transition 64k Lifecycle (`research_round216_part5_validation_and_64k.py`, `52.626s`)

- **Script:** `research_round216_part5_validation_and_64k.py` (`sha256=c460fc98acb9abda60f94246229da57c286496f5d659528e6d43e04e5738348a`)
- **Results:** `runs_v3/research_round216_part5_val64k/results.json` (`sha256=da631830686887d42fc54d29adb3cf9f0e38facb0e1765abe59af60f39f5d085`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Base commit:** `56b8ef7d1d7c47a153c7228272282805f6721df8`

| Item | Result | Summary |
| --- | --- | --- |
| `#11` | **`9 / 9 PASS`** | `valid_baseline` accepted; `bool_gen`, `float_gen`, `bool_mv`, `float_mv` → `invalid_int:*`; `short_ckpt_sha256` → `invalid_ckpt_sha256_format`; `missing_actual_store_id` → `key_mismatch`; `blank_inner_store_id` → `blank_store_id`; `duplicate_comb_id` → `duplicate_ids`. |
| `#12` | **`PASS`** | Two-store dynamic lifecycle exercising all 7 combinations (`G`, `M`, `A`, `G+M`, `G+A`, `M+A`, `G+M+A`): **`64,000`** scheduled, **`63,996`** served, **`4`** legal transient refusals, **`0`** errors, **`0`** disclosures (`99.9938%` availability). |

## Verification & Open Gates

- **Manifests & frozen worker:** All **5** Round 216 manifests (`phaseA`, `part2_ordered_audit`, `part3_recovery`, `part4_500_crashes`, `part5_val64k`) pass `sha256sum -c MANIFEST.sha256` and share identical `worker_sha256=23cf91aba447c6301f3d07f394041df5288927dc7fc02036d8fd8b4abdcd5869`.
- **Unit tests:** `OPENBLAS_NUM_THREADS=2 ~/clutch-venv/bin/python -m unittest test_manifold_v1 test_manifold_v2` → `60/60 OK` (`0.683s`, verified in Phase A on the unchanged frozen worker).
- **Open gates:**
  - Remaining Round 216 items: `#13` (bounded cache & authenticated serving economics), `#15` (complete utility frontier).
  - Independent Round 217 review (including native Windows confirmation of `ca5bb94`, `a30f6fc`, `28f914c`, `56b8ef7`, and the Part 5 commit).
  - Autonomous permanent writes and shared production serving remain in **shadow mode**.
