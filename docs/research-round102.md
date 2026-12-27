# Research Round 102 — Addressing Review Commit `2a682aa`

- **Baseline commit:** `13aa344a80689128a681681c491add9acd527156`
- **Review addressed:** `imf-engineering-review-temp` @ `2a682aa6fc1fbfaac9d8d620d04e37b47a78a9de`
- **Script:** `research_round102.py`
- **Artifact:** `runs_v3/research_round102/results.json` (`SHA-256: af1e1b3aa1c26e40e1626a962cb216975c1db4a003f6e74ac1bf6ef6ef8a49a8`, verified against `runs_v3/research_round102/MANIFEST.sha256`)
- **Runtime:** `9.60 s` (`exit 0`)
- **Unit tests:** `34/34 OK` (`test_manifold_v1.py` + `test_manifold_v2.py` in `0.421 s`)

## Code Changes (`manifold_v2.py`)

1. **Added `estimate_update_gain(m, delta, y_hat, se_y=0.0, z_margin=1.645)`:**
   $$\hat G = 2\delta^\top(\hat y - m) - \|\delta\|^2, \quad \mathrm{SE}(\hat G) = 2\,\mathrm{se}_y\,\|\delta\|$$
   Returns `(g_hat, se_g, accept)` where `accept = g_hat > z_margin * se_g`.
2. **Made `grouped_T` strictly permutation-invariant:**
   - Replaced first-row comparison with per-group coordinate diameter (`max(x) - min(x) <= input_tol`).
   - Replaced first-row input representative with the permutation-invariant group centroid (`mean_{i∈g} x_i`).
   - Added explicit finite-value and shape checks.

## Results

### Q1 — `estimate_update_gain` With Estimated Noise Scale `σ̂` (`40` Fresh Seeds, `64` Obs Budget)
Noise scale `σ̂` is estimated strictly from held-out verification residuals (`dof = n_v - d`), with **no oracle noise knowledge**.

| Arm | Mean served MSE | Mean rank | Useful / Harmful | Skipped useful |
| --- | ---: | ---: | ---: | ---: |
| `uncond_64` | `0.1185` | `1.23` | `5,404 / 996` | `0` |
| `uncond_32` | `0.1189` | `1.23` | `5,363 / 1,037` | `0` |
| `gain_no_margin` | `0.1187` | `1.23` | `4,826 / 450` | `219` |
| `gain_oracle_sigma` | `0.1180` | `1.23` | `4,297 / 24` | `484` |
| **`gain_est_sigma`** | **`0.1180`** | **`1.23`** | **`4,306 / 25`** | **`473`** |

**Takeaway:** Estimating `σ̂` from independent residuals matches the oracle-`σ` rule (`25` vs `24` harmful writes — **`97.6%` reduction** vs `uncond_32`) while matching or improving served MSE (`0.1180` vs `0.1189`) and preserving mean rank (`1.23`).

### Q2 — Actual `ImmutableIndexStoreV2` Publication & ALL-20-Doc Retrieval + Restart

| Arm | Mean MSE | Mean rank (20 docs) | Useful / Harmful | Max restart diff |
| --- | ---: | ---: | ---: | ---: |
| `uncond_prev` | `0.3154` | `2.03` | `1,899 / 501` | `0.000000` |
| **`gain_est_sigma_prev`** | **`0.3111`** | **`2.01`** | **`1,649 / 7`** | **`0.000000`** |

**Takeaway:** On the real publication/scoring path across all 20 documents, `gain_est_sigma_prev` cuts harmful writes by **`98.6%`** (`501 → 7`) while slightly improving both MSE (`0.3154 → 0.3111`) and rank (`2.03 → 2.01`).

### Q3 — Row-Order Invariance of `grouped_T`
- Exact `2a682aa` repro (`0, 8, 16 μrad`, `tol=1e-5`): **`6/6` permutations rejected**.
- `50` random permutations of valid grouped data: **`valid_perm_max_diff = 0.000e+00`**.

### Q4 — Prediction-Time Delayed Feedback Scoring (`delay ∈ {0, 100, 500}`)
Weights `(wg, wl)` are saved **at prediction time** and scored when the delayed audit arrives.

| Delay | `global` (hot / rare) | `pooled_50` (hot / rare) | `count_weighted` (hot / rare) | `local` (hot / rare) | **`adaptive_pred_time`** |
| ---: | ---: | ---: | ---: | ---: | ---: |
| `0` | `0.2599 / 0.2632` | `0.2145 / 0.2736` | `0.2160 / 0.2584` | `0.1933 / 0.3080` | **`0.2043 / 0.2711`** |
| `100` | `0.2652 / 0.2675` | `0.2244 / 0.2780` | `0.2264 / 0.2637` | `0.2059 / 0.3109` | **`0.2170 / 0.2762`** |
| `500` | `0.2844 / 0.2867` | `0.2623 / 0.2967` | `0.2641 / 0.2849` | `0.2551 / 0.3223` | **`0.2615 / 0.2964`** |

## Regression Tests Added (`test_manifold_v2.py`)

- `test_grouped_T_permutation_invariant_diameter`
- `test_estimate_update_gain_identity`
