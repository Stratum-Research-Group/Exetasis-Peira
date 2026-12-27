# Research Round 107 — Addressing Review Commit `fc4bb85`

- **Baseline commit:** `39b3dd98dbe52d96b0790db28051e1417b299488`
- **Review addressed:** `imf-engineering-review-temp` @ `fc4bb85d136410fdbe22835cb8879325e1c64ccd`
- **Script:** `research_round107.py`
- **Artifact:** `runs_v3/research_round107/results.json` (`SHA-256: a06bfaa42110287a590ff9af3b2a2a3adad751aa4c355b0e66ce1c5f4e68c94c`, verified against `runs_v3/research_round107/MANIFEST.sha256`)
- **Runtime:** `186.46 s` (`exit 0`)
- **Unit tests:** `40/40 OK` (`test_manifold_v1.py` + `test_manifold_v2.py` in `0.346 s`)

## Code Changes (`manifold_v2.py`)

1. **Added `verify_probe_only(x, m, delta, X_probe, Y_probe, alpha=0.05)`:** Computes uncertainty strictly from newly acquired probe rows (`nu_p = n_probe - rank(X_probe)`), abstaining with `"insufficient_probe_dof"` when `nu_p < 1`.
2. **Added `estimate_group_corr(Y_groups, group_ids)`:** One-way ICC intraclass correlation estimator clipped to `[0, 1]` from independent historical groups.
3. **Tightened `_student_t_upper_tail` integration domain:** Truncates the upper endpoint where `cos(theta)^(nu-1) < e^-70`, restoring `< 1e-17` tail accuracy even at `nu = 16,384` (down from `3.7e-7`).

## Results

### Q1 — Probe-Only vs Pooled Variance (`4,000` Trials/Cell, Zero Gain)

| `k` noisy probes | Pooled (30 exact + `k`) | **`verify_probe_only`** | Abstain rate |
| ---: | ---: | ---: | ---: |
| `1` | `51.40%` | **`0.00%`** | `100%` |
| `2` | `36.98%` | **`4.50%`** | `0%` |
| `4` | `26.90%` | **`5.73%`** | `0%` |
| `8` | `17.97%` | **`5.15%`** | `0%` |

### Q2 — Autonomous Historical Correlation Estimation (True `ρ=0.50`, `4,000` Trials/Cell)

| Policy | `ρ` used | Zero-gain accept |
| --- | ---: | ---: |
| `naive_0.0` | `0.000` | `20.87%` |
| `est_10g` | `0.468` | **`5.35%`** |
| `est_50g` | `0.512` | **`4.47%`** |
| `est_200g` | `0.506` | **`5.03%`** |
| `oracle_0.5` | `0.500` | `4.78%` |

### Q3 — Large-`ν` Tail Precision & Restart-Safe Spending Ledger
- `ν = 16`: `t_95 = 1.745884`, `tail_err = 1.39e-17`
- `ν = 16,384`: `t_95 = 1.644947`, `tail_err = 6.94e-18`
- Restart at `j=50`: `restart_exact_match = True`, `total_budget_spent = 0.049505 <= 0.05`

### Q4 — Delayed-Feedback Logistic Blend (`60` Seeds, `25%` Audits, `delay=100`)

| Regime | `signed` (hot / rare) | `decay` (hot / rare) | **`delayed_blend` (hot / rare)** |
| --- | ---: | ---: | ---: |
| `stable` | `0.10081 / 0.21385` | `0.13406 / 0.22576` | **`0.10723 / 0.21507`** |
| `rev=750` | `0.21142 / 0.24481` | `0.18487 / 0.24068` | **`0.18949 / 0.24151`** |
| `rev=250` | `0.23162 / 0.24384` | `0.32043 / 0.26150` | **`0.23653 / 0.24477`** |
| `mixed` | `0.22354 / 0.24439` | `0.21335 / 0.24192` | **`0.21541 / 0.24229`** |

## Regression Tests Added (`test_manifold_v2.py`)

- `test_large_nu_t_tail_and_probe_only_abstention`
- `test_estimate_group_corr_bounds`
