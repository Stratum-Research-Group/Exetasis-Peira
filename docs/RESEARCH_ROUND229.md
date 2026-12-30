# Round 229 Research Results (Review Baseline `cf36a5a`)

- **Base commit:** `af42ec1cadae79abc6d102f647640450aeb98f1a`
- **Review baseline:** `cf36a5a` (Round 228 independently reviewed + 15 Round 229 directions)
- **Status:** **Shadow mode maintained** for autonomous permanent writes and shared production serving pending independent review.
- **Frozen shared worker:** `round229_worker.py` (`sha256=8d9f5a3812f51aca3bd4d0e744b239b7ec5375ac6974799d127d087543d462f7`) — frozen before Phase A completion. **DO NOT edit** so all Round 229 manifests share one SHA-256.

## Phase A — All Five P0 Critical Correctness Fixes `#1`–`#5` (`research_round229_phaseA.py`, `0.315s`)

- **Script:** `research_round229_phaseA.py` (`sha256=bed24ea9ed0c237ae2f166a87474fb5b9967e45023dfd49f7cfdf635581a3820`)
- **Results:** `runs_v3/research_round229_phaseA/results.json` (`sha256=0a7d8f8729f56846ec5959026d195ad9711009aea05d0810663bc7711da55172`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Unit tests:** `OPENBLAS_NUM_THREADS=2 ~/clutch-venv/bin/python -m unittest test_manifold_v1 test_manifold_v2` → **`60/60 OK`** (`0.585s`)

| Finding (`cf36a5a`) | Fix in `round229_worker.py` | Verified Phase A Result |
| --- | --- | --- |
| `#1` Idempotency regression matrix | Reused `prop_id` with changed fact/payload/revision refused (`ok=false, mutated=false, outcome="unchanged"`) | **`PASS`** (`0` false acknowledgements; identical retry replays cleanly). |
| `#2` Incorrect pending attribution (`p1` vs `other`) | Filters `pending_ckpt_intents` strictly by `WHERE op_id = ?` and returns `mutated=False, outcome="unchanged"` on binding conflicts | **`PASS`** (`p1` pending → unrelated `other` returns `immutable_generation_binding_conflict, mutated=false, outcome="unchanged"`). |
| `#3` Mandatory strict oracle | `validate_response_oracle_v229` validates all 11 canonical keys independently with mandatory `expected_auth_rev`, `expected_ckpt_sha256`, `expected_comb`, `expected_revs` | **`PASS`** (accepts exact protected global-fill results & rejects mismatches). |
| `#4` Complete membership integrity | Malformed JSON, duplicate, overlapping, bool, and out-of-range IDs all refused with empty channels | **`PASS`** (`'not_json'` → `invalid_membership_schema, comb=[]`). |
| `#5` Live protected global-fill truncation | Retains full `k_total = k_act + k_dor` candidates from both channels before applying exact `A_p + R` global fill | **`PASS`** — empty dormant (`12` active, `k_act=7, k_dor=3`): `fixed_7_3 → 7`, **`protected_p7 → 10`**, **`protected_p9 → 10`**; populated exact match; **`0 / 10,000`** randomized FP64 reference mismatches across `p=0..10`. |

## Open Gates
- Round 229 Phase C priority `#13` (expand LID/NN local-geometry interference prediction to **≥30 independent disjoint pairs**) and `#12` (10-seed consolidation frontier).
- Independent native Windows confirmation of `round229_worker.py` (`#1`–`#5`).
- Autonomous permanent writes and shared production serving remain in **shadow mode**.
