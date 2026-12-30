# Round 227 Research Results (P0 Fixes `#1`–`#5` + Programme)

- **Base commit:** `fb0be32278c0dd9013bf887a519789e31cb8d917`
- **Status:** **Shadow mode maintained** for autonomous permanent writes and shared production serving pending independent review.
- **Frozen shared worker:** `round227_worker.py` (`sha256=556e99b15177ed5c00265fe5260a0f50dd90677e295d87d308f166791e989fc3`) — frozen before Phase A completion. **DO NOT edit** so all Round 227 manifests share one SHA-256.

## Phase A — All Five P0 Critical Correctness Fixes `#1`–`#5` (`research_round227_phaseA.py`, `0.165s`)

- **Script:** `research_round227_phaseA.py` (`sha256=6607f2829e079dc06e8fa66c6b760273a03f99105a283889212e4b1ca421bd82`)
- **Results:** `runs_v3/research_round227_phaseA/results.json` (`sha256=9ab0729e21fd4305f8505d2df18650b2345548f384a15d69d4c089ef6c4db212`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Unit tests:** `OPENBLAS_NUM_THREADS=2 ~/clutch-venv/bin/python -m unittest test_manifold_v1 test_manifold_v2` → **`60/60 OK`** (`0.563s`)

| Finding | Fix in `round227_worker.py` | Verified Phase A Result |
| --- | --- | --- |
| `#1` Empty membership returned 7 IDs | Removed silent `range(n_docs)` fallback; explicit empty membership returns `act=[], dor=[], comb=[], revs=[], reason=None` | **`6 / 6 PASS`** (`empty_0→0`, `active_1→1`, `dormant_3→3`, `sparse_7→7`, `sparse_9→9`, `sparse_10→10`). |
| `#2` Fail-closed authority validation | Requires BOTH `row_eligibility` AND `channel_membership` readable inside the same SQLite transaction | **`2 / 2 PASS`** (dropped `row_eligibility` & `channel_membership` both return `missing_authority_metadata`, `comb=[]`). |
| `#3` Global-ID tie resolution (`[64,65,0,1]` vs `[0,1,64,65]`) | `_select_global_id_tiesafe_v227` breaks ALL score ties strictly by `(-score, global_doc_id)` | **`PASS`** (identical scores across active `{0, 1}` and dormant `{64, 65}` return exact **`[0, 1, 64, 65]`**). |
| `#4` Truthful timeout & mutation classification | `unified_staged_worker_v227` reconciles SQLite state before returning any error (`unchanged` \| `committed` \| `indeterminate`) | **`PASS`** (`r0: outcome="committed", mutated=true`; lock timeout: `outcome="unchanged", mutated=false`). |
| `#5` Independent response-oracle reconstruction | `validate_response_oracle_v227` verifies exact `expected_ckpt_sha256`, `expected_comb`, and `expected_revs` | **`PASS`** (accepts valid match; rejects bad SHA, `[64,65,0,1]` order, and bad `revs`). |

## Open Gates
- Round 227 Phase B/C (`#6`–`#15`): recursive crash recovery, 3×64k lifecycle, consolidation accounting (`k=72..96`), independent held-out `d_eff`, preregistered `p=8` confirmation on fresh queries, and scaling.
- Independent native Windows confirmation of `round227_worker.py` (`#1`–`#5`).
- Autonomous permanent writes and shared production serving remain in **shadow mode**.
