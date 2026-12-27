# Research Round 105 — Addressing Review Commit `cb7c570`

- **Baseline commit:** `0200fa7dae868411464e665bdfe2ddf0137a7cac`
- **Review addressed:** `imf-engineering-review-temp` @ `cb7c570710ab2df163af7b142c71c825a09d4a5`
- **Script:** `research_round105.py`
- **Artifact:** `runs_v3/research_round105/results.json` (`SHA-256: dec4633d99dc8ea1a5fadff888374686345ffa5c1af397882ae3823018c1db1c`, verified against `runs_v3/research_round105/MANIFEST.sha256`)
- **Runtime:** `19.10 s` (`exit 0`)
- **Unit tests:** `37/37 OK` (`test_manifold_v1.py` + `test_manifold_v2.py` in `0.254 s`)

## Code Changes (`manifold_v2.py`)

Updated `verify_write_with_coverage(...)`:
- Added optional `group_ids` + `group_input_tol=1e-5` to collapse correlated duplicate verification rows into permutation-invariant group centroids `(X_g, Y_g)` after checking per-coordinate input diameter.
- Added strict validation that `operator_norm_bound` is finite and `>= 0` (raises `ValueError` otherwise).

## Results

### Q1 — Correlated Duplicate Evidence (`4,000` Trials/Cell, Zero Gain)

| `ρ` | Raw `40` rows | **Grouped `20` pair means** |
| ---: | ---: | ---: |
| `0.00` | `4.28%` | **`4.60%`** |
| `0.25` | `9.27%` | **`4.83%`** |
| `0.50` | `13.88%` | **`5.53%`** |
| `0.90` | `22.20%` | **`4.85%`** |
| `1.00` | `25.97%` | **`4.25%`** |

### Q2 — Operator-Norm Bound Misspecification (`cb7c570` Repro, True Gain `-2.916e-7`)

| Policy | Accept | Reason | `g_hat` |
| --- | :---: | --- | ---: |
| `default_tol_1e-3` | `True` | `ok` | `+1.652e-6` |
| `under_bound_L1` | `True` | `ok` | `+1.652e-6` |
| **`valid_bound_L2`** | **`False`** | `coverage_bias` | `+1.652e-6` |
| **`strict_tol_1e-6`** | **`False`** | `insufficient_coverage` | `0.000e+0` |

### Q3 — Cumulative Stream-Level Risk (`500` Episodes, `ν=16`)

| `K` attempts | Unadjusted FWER | **Bonferroni FWER (`α/K`)** | `t_bonf` |
| ---: | ---: | ---: | ---: |
| `1` | `0.040` | **`0.040`** | `1.746` |
| `5` | `0.236` | **`0.054`** | `2.583` |
| `20` | `0.642` | **`0.038`** | `3.197` |
| `100` | `0.996` | **`0.054`** | `3.850` |

### Q4 — Temporal Evidence Decay (`40` Seeds, `1,500` Steps, `25%` Audits, `delay=100`)

| Regime | `const_0.5` | `last_audit` | `decay_250` | `adaptive_tau_blend` |
| --- | ---: | ---: | ---: | ---: |
| `rev=750, flip=0%` | `0.2500 / 0.2500` | `0.2503 / 0.3176` | **`0.1848 / 0.2410`** | `0.2167 / 0.2547` |
| `rev=750, flip=10%` | `0.2500 / 0.2500` | `0.2893 / 0.3173` | **`0.2056 / 0.2442`** | `0.2273 / 0.2552` |
| `rev=250, flip=0%` | **`0.2500 / 0.2500`** | `0.5316 / 0.3251` | `0.3209 / 0.2606` | `0.2933 / 0.2609` |

## Regression Test Added (`test_manifold_v2.py`)

- `test_verify_write_group_ids_and_bound_validation`
