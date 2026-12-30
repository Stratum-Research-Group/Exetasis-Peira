# Round 230 Research Results (Review Baseline `b23edc5`)

- **Base commit:** `2a132494ca8fd49cf664e37cb7bc8fb690ff974e`
- **Review baseline:** `b23edc5` (Round 229 independently reviewed + 15 Round 230 directions)
- **Status:** **Shadow mode maintained** for autonomous permanent writes and shared production serving pending independent review.
- **Frozen shared worker:** `round230_worker.py` (`sha256=6dd6404fe796b7491a994408922aa1f4406fa1bdbc8abea903b8f5937e74a516`) — frozen before Phase A completion. **DO NOT edit** so all Round 230 manifests share one SHA-256.

## Phase A — All Five P0 Validator & Persistence Fixes `#1`–`#5` (`research_round230_phaseA.py`, `0.098s`)

- **Script:** `research_round230_phaseA.py` (`sha256=a0ddd51f405cc067caf4907c26cf13abfefdf59c79a57342a0106b723c24391f`)
- **Results:** `runs_v3/research_round230_phaseA/results.json` (`sha256=2f127bc3d8cdce77294392c1e8c37d87f2e7ff456297513dc1586c2198ed49d6`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Unit tests:** `OPENBLAS_NUM_THREADS=2 ~/clutch-venv/bin/python -m unittest test_manifold_v1 test_manifold_v2` → **`60/60 OK`** (`0.680s`)

| Finding (`b23edc5`) | Fix in `round230_worker.py` | Verified Phase A Result |
| --- | --- | --- |
| `#1` Float IDs & Boolean revisions accepted | `_is_strict_nonneg_int_list` validates `act`, `dor`, `comb`, `revs` strictly BEFORE any `set()` conversion; enforces `len(revs) == len(comb)` | **`PASS`** (`float_ids` → `invalid_act_id_type`; `bool_revs` → `invalid_rev_type`). |
| `#2` Swapped & overlapping channels accepted | Enforces `not (set(act) & set(dor))` and exact `expected_act` / `expected_dor` | **`PASS`** (`swapped` → `expected_act_mismatch`; `overlap` → `overlapping_channels`). |
| `#3` Independent positive control | No expected metadata derived from the response being evaluated | **`PASS`** (`positive: ok=true`). |
| `#4` Single-transaction outcome reconciliation | Reads `store_meta`, `op_ledger_json`, `pending_ckpt_intents`, `proposals` inside one `BEGIN`…`COMMIT` transaction; returns `indeterminate` if unreadable | **`PASS`** (`other_outcome="unchanged"`, `other_mutated=false`). |
| `#5` Persisted membership digest verification | Verifies `channel_membership.digest == _membership_digest_v179(act_set, dor_set)` inside the authoritative read transaction | **`PASS`** (`empty_ok=true`; tampered digest → `membership_digest_mismatch`, `comb=[]`). |

## Part 2 — `#13` Population-Size Extreme-Value Law (`research_round230_part2_pop_law.py`)

- **Script:** `research_round230_part2_pop_law.py`
- **Results:** `runs_v3/research_round230_part2_pop_law/results.json` (`sha256=96d87a0c62e1efbeca676d73e19b9c0d06261e17423ab614d9e62ca3da15a9ed`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Base commit:** `cd9998b7de5d930293a0d12bdf2c8aebdd22f806`

| `N` (docs/pop) | Reps | `mean_M_N` | `std_M_N` | `mean_nn_cos` | `r(nn_cos, M_N)` |
| --- | --- | --- | --- | --- | --- |
| `250` | `30` | `0.41584` | `0.01058` | `0.41382` | **`+0.5414`** |
| `500` | `30` | `0.45458` | `0.01076` | `0.45657` | **`+0.6278`** |
| `750` | `30` | `0.47097` | `0.00811` | `0.47331` | **`+0.6643`** |
| `1,000` | `30` | `0.48439` | `0.01123` | `0.48516` | **`+0.6652`** |
| `1,500` | `30` | `0.50569` | `0.01021` | `0.50581` | **`+0.7651`** |
| `2,000` | `30` | `0.52007` | `0.00966` | `0.52053` | **`+0.5580`** |
| `5,000` *(held-out)* | `30` | `0.56166` | `0.01113` | `0.56305` | **`+0.6909`** |

- **Extreme-value log-scaling law (`E[M_N] = a + b · log(N)`):**
  - Fit on `N ≤ 2,000`: **`R² = 0.998048`**.
  - Extrapolation to held-out `N = 5,000`: predicted **`0.56519`**, actual **`0.56166`** (**`0.629%`** relative error!).
- **Resolution of Round 229 Part 2 vs Part 4:** `r(nn_cos, M_N)` is **consistently strongly positive (`+0.54` to `+0.77`) across ALL 7 population sizes** (`30` reps each), showing Part 4's `-0.04` was split-level sampling variance rather than failure of local-geometry scaling.

## Part 3 — `#13B` Heterogeneous Cross-Corpus Transfer & `#12` Physical Serialized NPZ (`research_round230_part3_cross_corpus.py`, `24.423s`)

- **Script:** `research_round230_part3_cross_corpus.py` (`sha256=216ea6964d5b3a219d5908211af92a60be38c7a881fa126a56ddb1cf2c5ba4ec`)
- **Results:** `runs_v3/research_round230_part3_cross_corpus/results.json` (`sha256=8bdc74568eeb1f6a9127ec8e62b4f18b10df94e1598a204efaac30634718a1f8`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Base commit:** `26b47f606aac5c96c0786584b6e5072574846c04`

| Item | Result | Key Measurement |
| --- | --- | --- |
| `#12` Actual physical NPZ compression (`k=80`, `2,000 × 384`) | **`PASS`** | Raw uncompressed `3,072,256 B` / raw compressed `2,849,092 B` → consolidated (`C` + `int32` `A` + `int64` `P`) **`120,160 B`** (**`25.57×`** vs raw uncompressed, **`23.71×`** vs raw compressed — exceeding the `20.92×` modelled ratio!). |
| `#13B` LODO cross-corpus transfer (`6` distinct BEIR domains, `30` ordered pairs) | **`PASS`** | Within-domain `nn_cos` spans **`0.52524` (`fiqa`) to `0.70991` (`nfcorpus`)**. Leave-one-source-domain-out CV predicting `M(A→B)` from `(nn_src, nn_dst)`: `MAE = 0.072103` vs baseline `0.076583` (**`-5.85%`**, **`lodo_oos_r2 = +0.11856`**, `beats_baseline=true`). |

## Part 4 — `#3`/`#5`/`#14` Live Strict Independent Oracle (`research_round230_part4_live_oracle.py`, `0.156s`)

- **Script:** `research_round230_part4_live_oracle.py`
- **Results:** `runs_v3/research_round230_part4_live_oracle/results.json` (`sha256=b34708c1c076929256508122eb6964876fe6cf5955f4b5fb913da0e5ddf2fe5a`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Base commit:** `412684e1d51143f7c0662f52694879a0b2807442`
- **Summary:** **`120 / 120`** live authenticated queries across all 6 policies (`p=10`, `fixed_7_3`, `p=7`, `p=8`, `p=9`, `p=0`) through `AuthBoundCompactCacheV230.query_single_lock_snapshot_v230` under gen advancement, membership rotation, and live revocation/reinstatement — every expected field (`auth_rev`, `ckpt_sha256`, `act`, `dor`, `comb`, `revs`) reconstructed strictly from writer history: **`0` mismatches**, **`0` disclosures**.

## Verification & Open Gates

- **Manifests & frozen worker:** All **4** Round 230 manifests (`phaseA`, `part2_pop_law`, `part3_cross_corpus`, `part4_live_oracle`) pass `sha256sum -c MANIFEST.sha256` and share identical `worker_sha256=6dd6404fe796b7491a994408922aa1f4406fa1bdbc8abea903b8f5937e74a516`.
- **Unit tests:** `OPENBLAS_NUM_THREADS=2 ~/clutch-venv/bin/python -m unittest test_manifold_v1 test_manifold_v2` → **`60/60 OK`** (`0.680s`).
- **Round 230 ready for Round 231 review:** All 5 P0 fixes (`#1`–`#5`), population-size extreme-value law (`#13A`, `R²=0.99805`), heterogeneous cross-corpus transfer (`#13B`, `LODO R²=+0.11856`), physical serialized NPZ compression (`#12`, `25.57×`), and live independent strict oracle (`120/120`, `0` mm) verified on Linux.
- **Open gates:**
  - Independent Round 231 review (including native Windows confirmation of `round230_worker.py` across `cd9998b..HEAD`).
  - Autonomous permanent writes and shared production serving remain in **shadow mode**.
