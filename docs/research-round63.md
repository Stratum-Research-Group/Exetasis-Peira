# Research Round 63 — Equal-Storage Reversible Branching, Hybrid Evidence Recalibration, GLS Reconstruction, and Migration Failure Boundaries

- **Parent commit:** `552ad53d21c9bba5214550c7d5e649281ded4fed` (Round 62)
- **Script:** [`research_round63.py`](../research_round63.py) (SHA-256: verified via `results.json`)
- **Artifact:** [`runs_v3/research_round63/results.json`](../runs_v3/research_round63/results.json)
  (`results.json` SHA-256: `ccd126af49a5125a7ae4e3a0ed6cd04443283bbca0e8194017899acdd1732c30`, verified against [`MANIFEST.sha256`](../runs_v3/research_round63/MANIFEST.sha256))
- **Elapsed runtime:** `1.69 s`

## Summary

| # | Priority | Investigation | Key Finding | Verdict |
|---|---|---|---|---|
| **Q1** | Critical | Equal-storage reversible branching (`4,608 B` cap) | `cusum_reversible_capped_4` discovers **exact `4/4` permanent domains**, rejects **both bursts (`2/2`)**, triggers **`0` evictions**, and achieves `err = 0.605` (`1.99× ↓` vs `static = 1.206`). `naive_spawn_capped_4` gets lower `err = 0.546` at the cost of `3` LRU evictions and `6` spawns. | **Pass** |
| **Q2** | Critical | Hybrid evidence recalibration (`delay = 30`) | Blending label-free `U_geom_live` with delayed sparse logistic (`α = n/(n+20)`) cuts `mean_fact_err` below both components at every `p_label`: **`0.376`** at `5%` labels (**`mean_AUC = 0.959`**) and **`0.336`** at `50%` labels (**`mean_AUC = 0.989`**). | **Pass (`p=0.10/0.25` dip noted)** |
| **Q3** | High | Covariance-weighted GLS (`w = Σ⁻¹1 / 1ᵀΣ⁻¹1`) | `oracle_gls` excels everywhere (`0.026` accurate, `0.897` echo, `0.963` corr). `hyb_src` matches oracle on `repeated_accurate` (**`0.032` vs `0.026`**), **but both `emp_gls` (`7.814`) and `hyb_src` (`8.986`) fail on `repeated_misinfo_echo`** because the `12`-copy biased majority captures the empirical mean `x̄`. | **Pass (key negative finding)** |
| **Q4** | High | Migration failure boundaries (`n_trials = 250` iso, `40` OOD) | `isotropic`: `n_align = 80` gives **`0/250` failures** (95% Clopper–Pearson upper bound **`≤ 1.19%`**). `anisotropic`: needs **`n_align ≥ 96`** (`1.5d`). `heavy_tail_outliers`: **`0/40`** at `n_align = 80`. `subspace_shifted_48d`: **`P_fail = 1.000`** through `n_align = 192`. | **Pass** |

---

## Q1 — Equal-Storage Reversible Branching (`max_domains = 4`, `4,608 B`)

Each `12 × 12` float64 transition operator uses `1,152 B` (permanent budget `= 4,608 B`).

| Method | Permanent Doms / Bytes | Peak Doms (incl. branch) | Spawns / Prom | Discarded (Bursts) | Evictions | Mean Pred Err |
|---|---:|---:|---:|---:|---:|---:|
| `static_single_F` | `1` / `1,152 B` | `1` | `0` | `0` | `0` | `1.2059` |
| `naive_spawn_capped_4` | `4` / `4,608 B` | `4` | `6` | `0` | `3` | **`0.5464`** |
| **`cusum_reversible_capped_4`** | **`4` / `4,608 B`** | `5` (`5,760 B`) | **`3`** (`D1, D2_short, D3`) | **`5` (`2/2` bursts)** | **`0`** | `0.6048` |

`cusum_reversible_capped_4` achieves zero eviction churn and exact `4/4` domain discovery at equal permanent storage, trading `+0.058` mean prediction error during the `32`-step candidate fit+eval window against complete burst immunity.

---

## Q2 — Hybrid Evidence Recalibration (`delay = 30` steps)

Baselines: `static_R9_frozen` (`mean_AUC = 0.458`), `unsupervised_U_geom_live` (`mean_AUC = 0.917`, `mean_fact_err = 0.481`).

| `p_label` | `dynamic` Mean AUC / Ep3 / Fact Err | `hybrid` Mean AUC / Ep3 / Fact Err |
|---:|---:|---:|
| **`0.05`** | `0.823` / `0.972` / `0.453` | **`0.959`** / `0.950` / **`0.376`** |
| `0.10` | `0.827` / `0.988` / `0.451` | **`0.870`** / `0.644` / **`0.370`** |
| `0.25` | `0.830` / `0.987` / `0.449` | **`0.887`** / `0.683` / **`0.369`** |
| **`0.50`** | `0.821` / `0.957` / `0.457` | **`0.989`** / **`0.975`** / **`0.336`** |

The hybrid blend consistently lowers `mean_fact_err` across all four label fractions (`0.336–0.376` vs `0.449–0.457` dynamic and `0.481` unsupervised). The epoch-3 dip at `p_label = 0.10, 0.25` reflects the fixed blend threshold (`0.15`) interacting with mid-range `α(n)`.

---

## Q3 — Reliability-Aware Covariance-Weighted Reconstruction (Exact GLS)

$$w = \frac{\Sigma^{-1}\mathbf{1}}{\mathbf{1}^T\Sigma^{-1}\mathbf{1}}, \qquad \hat{x} = \sum_{i=1}^{K} w_i x_i.$$

| Scenario (`K=16`, `d=32`, `n_q=100`) | `naive_equal` | `oracle_gls` | `emp_reg_gls` (`w12`) | `hybrid_src_cov_gls` (`w12`) |
|---|---:|---:|---:|---:|
| **`repeated_accurate`** (`12` low-noise + `4` noisy) | `0.197` | **`0.026`** | `0.126` (`0.83`) | **`0.032` (`0.99`)** |
| **`repeated_misinfo_echo`** (`12` biased echo + `4` indep) | `7.490` | **`0.897`** | `7.814` (`0.77`) | `8.986` (`0.83`) |
| **`unbiased_corr_hetero`** (`12` corr unbiased + `4` indep) | `2.366` | **`0.963`** | `2.496` (`0.78`) | `2.399` (`0.76`) |

**Key scientific finding:** When a correlated majority (`12` of `16`) shares an unknown systematic bias, **empirical residual covariance centered on the naive mean `x̄` fails completely** (`emp_reg_gls = 7.814` vs `oracle_gls = 0.897`) because the biased majority captures `x̄` and makes the `4` unbiased independent sources appear to be high-variance outliers. A mild `0.5` source-correlation penalty (`hybrid_src_cov_gls = 8.986`) is insufficient to overturn a `12:4` majority — hard source-cluster deduplication before GLS weighting is required.

---

## Q4 — Migration Failure Boundaries (`k = 12, 6,144 B`, `τ_core = 2.0, τ_rare = 0.8`)

| Distribution (`n_trials`) | `n=64` `P_fail` (`c95`) | `n=80` `P_fail` (`c95`) | `n=96` `P_fail` (`c95`) | `n=128` `P_fail` (`c95`) | `n=192` `P_fail` (`c95`) |
|---|---:|---:|---:|---:|---:|
| `isotropic_baseline` (`250`) | `0.076` (`4.50`) | **`0.000` (`0.43`)** | `0.000` (`0.35`) | `0.000` (`0.28`) | — |
| `anisotropic_keys` (`40`) | `1.000` (`6.33`) | `0.100` (`2.08`) | **`0.000` (`1.54`)** | `0.000` (`1.15`) | `0.000` (`0.87`) |
| `heavy_tail_outliers` (`40`) | `0.125` (`5.08`) | **`0.000` (`0.87`)** | `0.000` (`0.69`) | `0.000` (`0.55`) | `0.000` (`0.41`) |
| `subspace_shifted_48d` (`40`) | `1.000` (`16.88`) | `1.000` (`17.33`) | `1.000` (`16.24`) | `1.000` (`16.84`) | `1.000` (`17.11`) |

- On `isotropic_baseline`, `0/250` failures at `n_align = 80` tightens the one-sided 95% Clopper–Pearson upper bound from `4.87%` (Round 62, `n=60`) to **`1.19%`**.
- Anisotropic keys (`1/(i+1)` spectrum) shift the safe boundary outward from `1.25d` (`80`) to **`1.50d` (`96`)**.
- Rank-deficient alignment coverage (`subspace_shifted_48d`) fails **`100%` of trials regardless of sample count**.

## Reproducibility

```bash
PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ~/clutch-venv/bin/python research_round63.py
```

Historical baselines (`runs/`, `runs_v3/A4/`, `runs_v3/ledger.csv`) were not modified.
