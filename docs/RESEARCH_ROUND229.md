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

## Part 2 — `#13` 32-Pair Disjoint Interference Prediction & `#12` 10-Seed Consolidation (`research_round229_part2_science.py`, `4.431s`)

- **Script:** `research_round229_part2_science.py` (`sha256=d881ea3559f1607b9921fb00004d1751c6c9b2ef15b998c19d09f75342376c5a`)
- **Results:** `runs_v3/research_round229_part2_science/results.json` (`sha256=b9e131ff47dc5203c691f2b858d4e271cc524932111491f046448a79b5e04ea3`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Base commit:** `9410626a550e9cab5c889efc7fc7ccaa8cf6e869`

### `#13` Disjoint-Pair Semantic-Interference Prediction (`32` globally shuffled disjoint pairs; `16` train / `16` held-out, `96,000` docs)

| Model | Held-out MAE | OOS `R²` (vs train mean) | `ΔMAE` 95% Bootstrap CI | Beats Baseline |
| --- | --- | --- | --- | --- |
| `train_mean_baseline` | `0.002484` | `0.00000` | — | — |
| **`nn_cos_mean` (local NN conc.)** | **`0.001670`** *(-32.8%)* | **`+0.54073`** | `[-0.001895, +0.000261]` | **`True`** |
| `ridge_all_5_a10` | `0.002044` | **`+0.39716`** | `[-0.001155, +0.000285]` | **`True`** |
| `spectral_entropy` | `0.001984` | **`+0.30669`** | `[-0.001606, +0.000519]` | **`True`** |
| `d_eff` | `0.002114` | **`+0.30303`** | `[-0.001360, +0.000492]` | **`True`** |
| `lid_median` | `0.002399` | **`+0.07416`** | `[-0.000207, +0.000051]` | **`True`** |
| `hubness_skew` | `0.002901` | `-0.40914` | `[-0.000044, +0.000855]` | `False` |

- **Scientific finding:** Removing contiguous-layout confounding yields **5 / 6 predictors achieving positive out-of-sample `R²`**, led by **`nn_cos_mean` (`R² = +0.54073`, `-32.8%` MAE)**. Paired bootstrap 95% CIs on `n=16` held-out pairs still narrowly cross `0.0`, so cross-corpus replication remains an open gate for formal `p < 0.05` confirmation.

### `#12` 10-Seed Consolidation Frontier (`2,000 × 384` real MiniLM, complete byte accounting)
- Reproduces **`k = 80`** as the first `k` passing `medoid ≥ 0.40`: **`medoid = 0.40225 ± 0.00270`**, centroid `0.55561`, raw vector ratio `25.00×`, **true byte ratio `20.92×`**. (`k=76`: `0.39915 ± 0.00271` `< 0.40`.)

## Part 3 — `#6` 2/8/32 Simultaneous Stores & `#14` Live-vs-Offline 6-Policy Equivalence (`research_round229_part3_equiv_scale.py`, `0.902s`)

- **Script:** `research_round229_part3_equiv_scale.py` (`sha256=c1a58a5406466d31cdf7da0f27c3b509c2edf0bed1dada29fe7ef631efef7a77`)
- **Results:** `runs_v3/research_round229_part3_equiv_scale/results.json` (`sha256=2a8a4b05b8d6665f7c9c658457288112cb83f050b537e2614bd6f5e965065557`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Base commit:** `79213bd1e3d574398a135b67cc3a9400b616327c`

| Item | Result | Key Measurement |
| --- | --- | --- |
| `#6` Simultaneous independent stores (`2, 8, 32`) | **`PASS`** | `2` stores: `26.21 ms`; `8` stores: `75.15 ms`; **`32` stores: `379.12 ms`** (`0` errors, `os_replace_restored=true` at all 3 scales). |
| `#14` Live-vs-offline 6-policy exact ordered equivalence | **`18 / 18 PASS`** | **`0 / 18`** mismatches across all 6 policies (`p=10`, `fixed_7_3`, `p=7`, `p=8`, `p=9`, `p=0`) × 3 layouts (`populated`, `empty_dormant`, `sparse`) with high-scoring dormant doc `15`, validated by `validate_response_oracle_v229`. |

## Part 4 — `#13` 64-Pair IID Replication (`research_round229_part4_nn_cos_64pairs.py`, `0.316s`)

- **Script:** `research_round229_part4_nn_cos_64pairs.py`
- **Results:** `runs_v3/research_round229_part4_nn_cos_64pairs/results.json` (`sha256=d4823cccedd4b2725f6520ec1f87b5658aabcb67cd1d3b9e2803f126b3a681bb`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Base commit:** `85988a8c2af631fda948073a6a544676019abbfe`
- **Honest negative replication:** On `64` disjoint globally shuffled pairs (`128 × 750 = 96,000` docs; `32` train / `32` held-out), `nn_cos_mean` did **not** replicate Part 2's `+0.541` `R²`: **`MAE = 0.003118`** vs constant baseline **`0.003086`** (**`oos_r2 = -0.04026`**, `ΔMAE 95% CI = [-0.000592, +0.000667]`, `sig=false`). Homogeneous IID slices of one corpus exhibit too little true variance (`~0.003`) to validate a general interference law — **genuinely heterogeneous cross-corpus pairs** are required.

## Verification & Open Gates

- **Manifests & frozen worker:** All **4** Round 229 manifests (`phaseA`, `part2_science`, `part3_equiv_scale`, `part4_nn_cos_64pairs`) pass `sha256sum -c MANIFEST.sha256` and share identical `worker_sha256=8d9f5a3812f51aca3bd4d0e744b239b7ec5375ac6974799d127d087543d462f7`.
- **Unit tests:** `OPENBLAS_NUM_THREADS=2 ~/clutch-venv/bin/python -m unittest test_manifold_v1 test_manifold_v2` → **`60/60 OK`** (`0.585s`).
- **Open gates:**
  - Independent Round 230 review (including native Windows confirmation of `round229_worker.py` across `9410626..HEAD`).
  - Autonomous permanent writes and shared production serving remain in **shadow mode**.
