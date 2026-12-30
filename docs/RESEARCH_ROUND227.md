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

## Part 2 — Phase B: `#6`–`#9` Isolation, RW Sync, Multi-Pending & Recursive Recovery (`research_round227_part2_phaseB.py`, `14.827s`)

- **Script:** `research_round227_part2_phaseB.py`
- **Results:** `runs_v3/research_round227_part2_phaseB/results.json` (`sha256=1f4a583411ce175e27327007b43d4596a17eddd0575555dd1ae91c18636b6e81`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Base commit:** `29a6f5bb348432277e9dcea86c4a50988974f684`

| Item | Result | Key Measurement |
| --- | --- | --- |
| `#6` Cross-store isolation & `os.replace` restore | **`PASS`** | Writer B committed in **`7.85 ms`** *(budget `150 ms`)* while Writer A paused `500 ms`; `os_replace_restored=true`. |
| `#7` Deterministic RW sync | **`PASS`** | Gen-2 publish, membership migration (`mv=2`), and live revocation of doc `2` all validated against `validate_response_oracle_v227`. |
| `#8` Multi-pending queue (`2, 4, 8, 16`) | **`PASS`** | All 4 return `predecessor_intact=true, requires_retry=true, mutated=false`. |
| `#9` `500` genuine exits + recursive recovery (`d=1,2,4,8,16`) | **`500 / 500 PASS`** | `100/100` at all 5 boundaries (`after_mem_replace`, `before_ckpt_replace`, `before_ckpt_meta`, `after_idx_save`, `after_journal`); all 5 recursive depths converge to `[1, 2]` with `idempotent_noop=true`. |

## Verification & Open Gates

- **Manifests & frozen worker:** Both Round 227 manifests (`phaseA`, `part2_phaseB`) pass `sha256sum -c MANIFEST.sha256` and share identical `worker_sha256=556e99b15177ed5c00265fe5260a0f50dd90677e295d87d308f166791e989fc3`.
- **Unit tests:** `OPENBLAS_NUM_THREADS=2 ~/clutch-venv/bin/python -m unittest test_manifold_v1 test_manifold_v2` → **`60/60 OK`** (`0.563s`).
- **Open gates:**
  - Round 227 Phase C (`#10`–`#15`): `3×64k` lifecycle, `ENOSPC`/backup, consolidation accounting (`k=72..96`), independent held-out `d_eff`, preregistered `p=8` confirmation on fresh queries, and scaling.
  - Independent native Windows confirmation of `round227_worker.py` (`#1`–`#9`).
  - Autonomous permanent writes and shared production serving remain in **shadow mode**.
