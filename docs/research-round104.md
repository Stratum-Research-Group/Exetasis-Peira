# Research Round 104 — Addressing Review Commit `a581ed4`

- **Baseline commit:** `e49bf8daa580133c1c8ee45ed3588de484acb0a9`
- **Review addressed:** `imf-engineering-review-temp` @ `a581ed44d881ea578e8832669824e060bd95eb3a`
- **Script:** `research_round104.py`
- **Artifact:** `runs_v3/research_round104/results.json` (`SHA-256: 3e0911b66ab9ec4cba953ce60bc198bea4ef07008fda42b81039928427362ffb`, verified against `runs_v3/research_round104/MANIFEST.sha256`)
- **Runtime:** `7.55 s` (`exit 0`)
- **Unit tests:** `36/36 OK` (`test_manifold_v1.py` + `test_manifold_v2.py` in `0.292 s`)

## Code Changes (`manifold_v2.py`)

1. **Single retained SVD spectrum in `verify_write_with_coverage`:** Computes `svd(X_v)` once with relative cutoff `rcond * sv[0]` to derive inverse, projector, `rank`, and residual degrees of freedom `nu = n - rank` — eliminating the rescaling inconsistency.
2. **Cauchy-Schwarz missing-direction bias bound:** Added optional `operator_norm_bound = L`, subtracting `2 * L * ||delta|| * ||r||` from the gain lower bound and reporting `"coverage_bias"` when rejected by unobserved bias.
3. **Automatic DOF-matched Student-`t` calibration (`_t_crit_95(nu)`):** When `t_margin is None`, selects one-sided `t_{0.95, nu}` automatically (`nu` for directional, `nu * d_out` for isotropic scalar) with zero SciPy dependency.

## Results

### Q1 — Partial-Coverage Bias Bound (`a581ed4` Repro)

| `ε` | `g_hat` | True gain | Unpenalized tol | CS bound (`L=1.0`) |
| ---: | ---: | ---: | :---: | :---: |
| `0.0001` | `+5.10e-09` | `-9.00e-10` | Accept (`ok`) | **Reject (`coverage_bias`)** |
| `0.0009` | `+4.13e-07` | `-7.29e-08` | Accept (`ok`) | **Reject (`coverage_bias`)** |
| `0.0050` | `0.00e+00` | `-2.25e-06` | Reject (`insufficient_coverage`) | **Reject (`coverage_bias`)** |
| `0.0500` | `0.00e+00` | `-2.25e-04` | Reject (`insufficient_coverage`) | **Reject (`coverage_bias`)** |

### Q2 — Zero-Gain Boundary Calibration (`4,000` Trials / Cell) & Rescaling Invariance

| `ν` | `t_{0.95, ν}` | Fixed `1.7459` | **Auto DOF** |
| ---: | ---: | ---: | ---: |
| `1` | `6.3138` | `16.88%` | **`5.55%`** |
| `4` | `2.1318` | `7.83%` | **`4.95%`** |
| `16` | `1.7459` | `5.68%` | **`5.68%`** |
| `48` | `1.6772` | `4.20%` | **`4.88%`** |

Rescaling `I_16` by `1e-12`, `1.0`, and `1e+12`: all return `(False, "insufficient_dof")`.

### Q3 — Fresh-Seed `20/20` Confirmation (`30` Seeds, `24` Steps)

| Noise structure | Method | Harmful | Useful | Mean MSE | Mean rank |
| --- | --- | ---: | ---: | ---: | ---: |
| `isotropic` | `uncond_20` | `592` | `3,008` | `0.15980` | `1.3150` |
| `isotropic` | `dir_fixed_1746` | `29` | `2,472` | `0.15723` | `1.3031` |
| `isotropic` | **`dir_auto_dof4`** | **`20`** | `2,437` | **`0.15700`** | **`1.3017`** |
| `aniso_rotated_80pct` | `uncond_20` | `584` | `3,016` | `0.15977` | `1.3125` |
| `aniso_rotated_80pct` | `dir_fixed_1746` | `39` | `2,361` | `0.15681` | `1.2997` |
| `aniso_rotated_80pct` | **`dir_auto_dof4`** | **`27`** | `2,316` | **`0.15654`** | **`1.2972`** |

### Q4 — Reversal Delayed Audits vs Constant `0.5p` Baseline (`t=750`, `delay=100`)

| Policy | Hot MSE | Rare MSE |
| --- | ---: | ---: |
| **`const_0.5`** | **`0.2500`** | **`0.2500`** |
| `global` | `0.2650` | `0.2629` |
| `count_weighted` | `0.2776` | `0.2650` |
| `adaptive_pred_time` | `0.2843` | `0.2853` |
| `local` | `0.3153` | `0.3281` |

## Regression Test Added (`test_manifold_v2.py`)

- `test_verify_write_rescaling_and_partial_bias`
