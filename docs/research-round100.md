# Research Round 100 — Addressing Review Commit `87ad1f2`

- **Baseline commit:** `53417547873653e5e2ef50bb3594f4ceefc73af7`
- **Review addressed:** `imf-engineering-review-temp` @ `87ad1f2df8ae1d79eee6b1a969168f5228fdb8e8`
- **Script:** `research_round100.py`
- **Artifact:** `runs_v3/research_round100/results.json` (`SHA-256: eeae882405426853cd2bfdf9661eec9449da2fc42b6980744b1d4787348b89bb`, verified against `runs_v3/research_round100/MANIFEST.sha256`)
- **Runtime:** `60.58 s` (`exit 0`)
- **Unit tests:** `32/32 OK` (`test_manifold_v1.py` + `test_manifold_v2.py` in `0.277 s`)

## Code Changes (`manifold_v2.py`)

1. **Added `grouped_T(R_m, X_m, group_ids)`:**
   $$T_{\mathrm{group}} = \frac{\|\sum_g x_g s_g^\top\|_F^2}{\sum_g \|s_g\|^2} - 1, \quad s_g = \sum_{i \in g} r_i$$
   Eliminates within-group cross terms so a single frozen zero-correlation threshold transfers across unknown repeat noise correlations. Zero-energy guard at `1e-24`.
2. **Closed uninitialized-store overwrite hole (`ImmutableIndexStoreV2.save_checkpoint`):**
   - Tightened ancestry check from `if parent_dig is not None and parent_dig != disk_digest:` to `if parent_dig != disk_digest:`.
   - Creating a non-existent destination and exact idempotent retries still succeed; an independently constructed store (`_parent_digest = None`) attempting to overwrite an existing destination with different content now raises `ValueError`.

## Results

### Q1 — Single Frozen `ρ=0` Threshold Transfer (`512` Exact Rows, `1,000` Cal / `1,000` Eval)
Frozen cutoffs calibrated once at `ρ=0.0`: `pooled_T = +0.06021`, `grouped_T = +0.05841`.

| `ρ` | `gen` (`pooled_T`) | `gen` (`grouped_T`, `lo95`) | `grouped_T` worst wrong (`s=0.15`) | `s=0.20` | `s=0.30` |
| ---: | ---: | ---: | ---: | ---: | ---: |
| `0.00` | `0.969` | **`0.970`** (`0.957`) | `0.070` | **`0.002`** | **`0.000`** |
| `0.25` | `0.023` | **`0.977`** (`0.966`) | `0.120` | **`0.001`** | **`0.000`** |
| `0.50` | `0.000` | **`0.976`** (`0.965`) | `0.158` | **`0.010`** | **`0.000`** |

**Takeaway:** A single frozen zero-correlation threshold keeps `grouped_T` genuine acceptance rock-solid (`97.0–97.7%`, lower 95% bound `≥ 0.957`) with worst-angle wrong acceptance `≤ 1.0%` at `s=0.20` and `0.0%` at `s=0.30` across all three unknown correlations. `s=0.15` remains above 5% (`0.070–0.158`).

### Q2 — Candidate-Derived Verification Residuals (`R = Y_obs - X_obs @ D_cand.T`)
No label-injected noise. Identical residual computation for every candidate mapping across `60` seeds × `40` steps (`A → B` change + `B → A` reversal).

| Arm | Mean served MSE | Mean perm MSE | Useful / Harmful | Mean target rank |
| --- | ---: | ---: | ---: | ---: |
| `feedback_only` | `0.6753` | `0.7168` | `0 / 0` | `4.28` |
| `forced_reject` | `0.7168` | `0.7168` | `0 / 0` | `4.28` |
| `gate_disabled` | `1.1078` | `1.1078` | `360 / 2,040` | `5.48` |
| `random_exact_count` | `0.5211` | `0.5211` | `37 / 281` | `2.38` |
| **`gate_enabled`** | **`0.1915`** | **`0.1915`** | **`329 / 0`** | **`1.23`** |

### Q3 — Uninitialized Fresh-Store Overwrite Guard
- `A_then_B`: `blocked = True`, `retry_ok = True`, `intact = True`
- `B_then_A`: `blocked = True`, `retry_ok = True`, `intact = True`

### Q4 — Truly Infrequent Facts (`50` hot = `90%`, `50` rare = `10%`) With Delayed Audits
`20` seeds, `1,500` steps/seed, `25%` audit probability, true queue delay `∈ {0, 10, 100}` steps.

| Delay | `global` (hot / rare) | `pooled_50` (hot / rare) | `count_weighted` (hot / rare) | `local` (hot / rare) |
| ---: | ---: | ---: | ---: | ---: |
| `0` | `0.2531 / 0.2477` | `0.3053 / 0.1223` | `0.2683 / 0.2312` | `0.3664 / 0.0410` |
| `10` | `0.2553 / 0.2465` | `0.3075 / 0.1219` | `0.2705 / 0.2302` | `0.3686 / 0.0411` |
| `100` | `0.2774 / 0.2336` | `0.3289 / 0.1171` | `0.2920 / 0.2190` | `0.3893 / 0.0415` |

## Regression Tests Added (`test_manifold_v2.py`)

- `test_grouped_T_singletons_and_zero_guard`
- `test_uninitialized_store_cannot_overwrite_existing_checkpoint`
