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

## Part 3 — Phase C: `#12` Complete Accounting, `#13` Disjoint `d_eff` & `#14` Fresh `climate-fever` 5-Arm Evaluation (`research_round227_part3_phaseC.py`, `105.931s`)

- **Script:** `research_round227_part3_phaseC.py` (`sha256=225c61e2a7d6c550fa45d6413d03a68568cec70084a2500e1777d656dbcd0186`)
- **Results:** `runs_v3/research_round227_part3_phaseC/results.json` (`sha256=54977d95d853bb92a6efe791b6c4dab11e40c5fa9a6e335ee6c527f1e019ba5b`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Base commit:** `a9c6fb3c22c118e5bad1152264b9cce789d34bc5`

### `#12` Consolidation Complete Storage Accounting (`k=72..96`, `3` seeds, `2,000 × 384` MiniLM)
- At **`k = 80`** (first `k` passing `medoid ≥ 0.40` at **`0.40375`**, centroid `0.55630`): raw vector-count ratio is `25.00×`; **true byte ratio (vectors + `int32` assignments + `8 B` provenance) is `20.92×`**. (`k=76`: `medoid=0.39941` `< 0.40`.)

### `#13` Disjoint-Pair `d_eff` Prediction (`10` disjoint `5,000`-doc pairs, NO shared docs)
- **Honest negative result:** `d_eff` linear regression **`MAE = 0.076324`** vs constant training-mean baseline **`MAE = 0.058887`** (**`oos_r2 = -1.82348`**, `deff_beats_baseline=false`). The earlier `-0.884` correlation on contiguous slices does **not** generalize to disjoint pairs as a linear predictor.

### `#14` Independent `climate-fever` Evaluation (fresh seeds `201..205`, `1,535` queries)

| Policy | Mean `nDCG@10` | Mean Active Loss | Max CP 95% Upper | `5%` / `1%` Gate | Mean Dormant Hit@10 |
| --- | --- | --- | --- | --- | --- |
| `active_only` (`p=10`) | `0.23218` | `0.0000%` | `0.4210%` | **`PASS` / `PASS`** | `0.000%` |
| **`protected_p9` (`p=9`)** | **`0.30883`** | **`2.3040%`** | **`4.1674%`** | **`PASS` / `FAIL`** | **`22.606%`** |
| `protected_p8` (`p=8`) | `0.33056` | `4.9491%` | `7.2709%` | **`FAIL` / `FAIL`** | `32.469%` |
| `fixed_7_3` (`p=7`) | `0.34264` | `8.5489%` | `11.4514%` | **`FAIL` / `FAIL`** | `39.075%` |
| `unrestricted` (`p=0`) | `0.35621` | `16.4616%` | `22.8557%` | **`FAIL` / `FAIL`** | `48.169%` |

- **Policy conclusion:** Do **not** adopt `p=8` globally — `p=8` passes `1%` on `nq` (`0.897%`) but fails even `5%` on `climate-fever` (`7.271%`). Keep **`p=9`** as the conservative default.

## Part 4 — `#10` `3×64k` Dual-Store Lifecycle & `#11` `ENOSPC`/Backup (`research_round227_part4_lifecycle.py`, `85.075s`)

- **Script:** `research_round227_part4_lifecycle.py`
- **Results:** `runs_v3/research_round227_part4_lifecycle/results.json` (`sha256=69c518bb0350b9c9d1743ea90176e7052cca2fb9b8f677b55332e5e08e7eaa79`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Base commit:** `905a8099819ca69d2a6c20afe1788162647c6936`

| Item | Result | Key Measurement |
| --- | --- | --- |
| `#10` `3 × 64,000`-request dual-store lifecycle | **`192,000 / 192,000 PASS`** | All 3 independent runs (`64,000/64,000` each) validated against `validate_response_oracle_v227`: **`0` disclosures**, **`0` errors**. |
| `#11` `ENOSPC` + backup/restore revocation | **`PASS`** | `caught_enospc=true`, `post_restore_revoked_ok=true` (revoked doc `2` excluded after restore). |

## Part 5 — `#15` Million-Document GPU Scaling (`57,638 → 1,000,000`, `research_round227_part5_1m_scale.py`, `14.305s`)

- **Script:** `research_round227_part5_1m_scale.py`
- **Results:** `runs_v3/research_round227_part5_1m_scale/results.json` (`sha256=651c596ed30a9bf4579ed105dedf283a0d9e16bd9df2dfcace9d3c0510085190`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Base commit:** `49060249faaa8a6edc988a41925661272e16790c`
- **Hardware:** `NVIDIA GeForce RTX 5060 Ti` (exact FP32, `1,000` queries/scale, `rec@10` vs CPU NumPy FP32 on `20` queries/scale)

| Scale | Docs (`N`) | Synthetic Added | Matrix MiB | Cold (incl. H2D) | Warm `p50` | Warm `p95` | Batched `1k` QPS | `rec@10` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `57638_real` | `57,638` | `0` | `84.42` | `1004.6 ms` *(CUDA init)* | `2.484 ms` | `2.907 ms` | `37,596.5` | **`1.0`** |
| `100k_real` | `100,000` | `0` | `146.48` | `14.8 ms` | `2.664 ms` | `3.042 ms` | `26,621.8` | **`1.0`** |
| `250k_mixed` | `250,000` | `150,000` | `366.21` | `35.8 ms` | `3.242 ms` | `3.590 ms` | `9,283.3` | **`1.0`** |
| `500k_mixed` | `500,000` | `400,000` | `732.42` | `61.1 ms` | `4.139 ms` | `4.538 ms` | `4,908.7` | **`1.0`** |
| **`1m_mixed`** | **`1,000,000`** | `900,000` | **`1,464.84`** | **`121.6 ms`** | **`8.539 ms`** | **`8.752 ms`** | **`2,497.6`** | **`1.0`** |

## Verification & Open Gates

- **Manifests & frozen worker:** All **5** Round 227 manifests (`phaseA`, `part2_phaseB`, `part3_phaseC`, `part4_lifecycle`, `part5_1m_scale`) pass `sha256sum -c MANIFEST.sha256` and share identical `worker_sha256=556e99b15177ed5c00265fe5260a0f50dd90677e295d87d308f166791e989fc3`.
- **Unit tests:** `OPENBLAS_NUM_THREADS=2 ~/clutch-venv/bin/python -m unittest test_manifold_v1 test_manifold_v2` → **`60/60 OK`** (`0.563s`).
- **Round 227 complete:** **`15 / 15` directions executed and verified on Linux.**
- **Open gates:**
  - Independent Round 228 review (including native Windows confirmation of all 5 Round 227 commits starting at `29a6f5b`).
  - Autonomous permanent writes and shared production serving remain in **shadow mode**.
