# Research Round 108 — Addressing Review Commit `e9ce389`

- **Baseline commit:** `703759e1a3d1005a126c8a135f2573f15365e5a3`
- **Review addressed:** `imf-engineering-review-temp` @ `e9ce389f81059b435f93b314c3306d3e8c272d6b`
- **Script:** `research_round108.py`
- **Artifact:** `runs_v3/research_round108/results.json` (`SHA-256: 2bb396182359056ffee7df590bf174a4ee6f3971e5f9a550975b16a9fa79d98c`, verified against `runs_v3/research_round108/MANIFEST.sha256`)
- **Runtime:** `40.79 s` (`exit 0`)
- **Unit tests:** `42/42 OK` (`test_manifold_v1.py` + `test_manifold_v2.py` in `0.426 s`)

## Code Changes (`manifold_v2.py`)

1. **Closed missing-direction loophole in `verify_probe_only`:** Default `max_unobserved_frac` tightened to `1e-10` when no `operator_norm_bound` is provided; optional Cauchy-Schwarz bias penalty `2 * L * ||delta|| * ||r||` added when a defensible bound is supplied.
2. **Added `estimate_directional_group_corr(Y_groups, group_ids, direction)`:** Projects residuals onto `delta / ||delta||` before computing one-way ICC so uncorrelated coordinates do not dilute the correlation estimate.
3. **Added `RiskBudgetLedger`:** Atomic `mkstemp` + `fsync` + `os.replace` persistent alpha-spending ledger reserving `(decision_id -> (j, alpha_j))` before releasing each allocation (idempotent on retries, monotonic across crashes/restarts).

## Results

### Q1 — `verify_probe_only` Missing-Direction Loophole (`e9ce389` Repro)

| `ε` | Unbounded (no probe) | After probe on `(0,1)`: `D_-` / `D_+` |
| ---: | :---: | :---: |
| `1e-06` | Reject (`insufficient_coverage`) | `True / True` (both positive gain) |
| `1e-04` | Reject (`insufficient_coverage`) | `True / True` (both positive gain) |
| **`9e-04`** | **Reject (`insufficient_coverage`)** | **`False / True`** |
| **`1e-02`** | **Reject (`insufficient_coverage`)** | **`False / True`** |

### Q2 — Directional ICC vs Pooled ICC (`20` Histories × `1,000` Null Decisions)

| True `ρ` | Mean pooled ICC | **Mean directional ICC** | Pooled FA | **Directional FA** | Oracle FA |
| ---: | ---: | ---: | ---: | ---: | ---: |
| `0.50` | `0.0294` | **`0.4899`** | `19.11%` | **`5.36%`** | `5.19%` |
| `0.90` | `0.0565` | **`0.8998`** | `22.57%` | **`4.91%`** | `4.93%` |

### Q3 — Persistent Crash-Safe `RiskBudgetLedger`
- `unique_allocations = 100/100`, `dup_retry_ok = True`, `total_spent = 0.049505 <= 0.05`.

### Q4 — Phase-Transition Discounted Evidence Blending (`60` Paired Streams, Phase 2 Hot MSE)

| Transition | `decay` | `cum_blend` | `disc_blend` | `disc_neutral` |
| --- | ---: | ---: | ---: | ---: |
| `250 → stable` | **`0.15769`** | `0.24767` | `0.16752` | `0.16788` |
| `stable → 250` | `0.30715` | `0.34823` | `0.32766` | **`0.27434`** |
| `750 → 250` | `0.34545` | `0.34162` | `0.31498` | **`0.27634`** |
| `250 → 750` | **`0.20884`** | `0.28299` | `0.22576` | `0.22950` |

## Regression Tests Added (`test_manifold_v2.py`)

- `test_verify_probe_only_partial_coverage_pair`
- `test_directional_icc_and_risk_budget_ledger`
