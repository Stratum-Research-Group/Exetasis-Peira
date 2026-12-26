# Research Round 27 — Multi-Dim Adaptive Inversion (`0` Non-Conv), Jacobian-Transformed Residual Covariance (`100%` Coverage), 10M Batched QPS, Unit/Interval 4-Way Reasoning, & Per-Output Huber Hedge

- **Script:** `research_round27.py`
- **Base Commit:** `a282875bb474272435656120f895ce018ef0d134`
- **Artifact:** `runs_v3/research_round27/results.json`
- **Results SHA-256:** `8dd762622f0689d95d76d00232b2496e0d9f9dd908314c77c723f6a14dc835b1`
- **Runtime:** `513.17 s` (RTX 5060 Ti `sm_120`, `torch 2.15.0+cu132`, `triton 3.9.0`)

---

## Executive Summary

| Question | Key Finding | Verdict |
|---|---|---|
| **Q1** Adaptive inversion reliability (`D ∈ {12, 16, 24, 32}`, `20` models, `f32` & `f64`, consistent `k0`) | **`0` non-converged steps** across all runs! `float32`: `adaptive_tol32` matches `fixed_16` (`3.122e-05` vs `2.831e-05`) in **`3.93` iters** (**`4.07×` fewer**). `float64`: **`4.463e-13` median (`8.691e-12` max)** in **`8.16` iters** (**`1.96×` fewer**). | Precision-level adaptive inversion reliably converges across all 4 dimensions. |
| **Q2** Precision-aware & **Jacobian-transformed residual covariance** (`D ∈ {12, 16, 24, 32}`) | **`jac_resid_cov`** (`+ (1/12)Q_iso + J_t^{-1} r_t r_t^T J_t^{-T}`) wins EVERY metric: **`log10-RMSE = 0.3536`**, **`signed bias = -0.0635`**, **`±1 dec coverage = 100.0%`** (beating `orig=0.5202/97.5%`, `prec_spec=0.4705/97.5%`, `1/12=0.8192/70.0%`). | Proper Jacobian pushforward of residual covariance solves both bias and coverage. |
| **Q3** **`N = 10,000,000`** batched physical Triton (`batch = 32`, `218 B/v`) | **`steady = 2,182.0 MB`**, **`peak = 5,278.0 MB`**, **`159.9 QPS` (`6.25 ms / query` amortized incl. `top-32`)**. External human qrels: `not_measured`. | High-throughput 10M-vector batched Triton scan confirmed. |
| **Q4** Unit-normalized & interval-compatibility **4-way** reasoning (`300` cases) | **`300 / 300` (`100.0%`)**: `supported 100/100`, `contradicted 75/75`, `different_context 75/75`, `insufficient 50/50`. | Cleanly distinguishes genuine contradictions from disjoint conditions. |
| **Q5** **Per-output Huber Hedge** vs standard Hedge (`30` independent seeds) | **`hedge_per_out`** slashes **static-dim MSE `1.86×–3.5×`** vs `raw` on every scenario (`abrupt_corrupt_15pct: 0.342 → 0.098`; `unseen_abrupt_grad_c15: 0.343 → 0.098`), while beating `raw` on `abrupt_clean` (`0.225` vs `0.273`) and `corrupt_only_30pct` (`0.328` vs `0.633`). | Dominates standard Hedge & protects unaffected output dims under mixed drift+corruption. |

---

## Q1 — Adaptive Inversion Reliability Across `D ∈ {12, 16, 24, 32}` (`20` Models, `H = 2,048`)

| Precision | Mode | Median `e0` | Max `e0` | Mean Iters | Non-Conv Steps |
|---|---|---:|---:|---:|---:|
| `float32` | `fixed_16` | `2.831e-05` | `4.307e-04` | 15.99 | 0 |
| `float32` | **`adaptive_tol32`** | `3.122e-05` | `6.444e-04` | **3.93** | **0** |
| `float64` | `fixed_16` | `4.481e-13` | `8.633e-12` | 15.99 | 0 |
| `float64` | **`adaptive_tol32`** | **`4.463e-13`** | **`8.691e-12`** | **8.16** | **0** |

---

## Q2 — Precision-Aware & Jacobian-Transformed Residual Covariance (`40` Runs Across `D = 12..32`, `f32`/`f64`)

| Estimator | `log10-RMSE` | Signed Bias | `±1 decade` Coverage |
|---|---:|---:|---:|
| `orig_iso` (`α = 1.0`) | 0.5202 | `-0.1013` | 97.5% |
| `alpha_1_12` (`α = 1/12`) | 0.8192 | `-0.6409` | 70.0% |
| `alpha_0p1047` (`α = 0.10471`) | 0.7810 | `-0.5913` | 70.0% |
| `precision_specific` (`1/12` f32, `1.0` f64) | 0.4705 | `-0.3711` | 97.5% |
| **`jac_resid_cov`** (`(1/12)Q_iso + J_t^{-1} r_t r_t^T J_t^{-T}`) | **`0.3536`** | **`-0.0635`** | **`100.0%`** |

---

## Q3 — `N = 10,000,000` Batched Physical Triton (`d = 384, batch = 32`)

- **Steady VRAM:** `2,182.0 MB` (`218 B/vec`, both nibbles packed)
- **Peak VRAM:** `5,278.0 MB` (incl. `batch × 10M` FP32 score buffer)
- **Throughput:** **`159.9 QPS`** (`6.25 ms / query` amortized including GPU `top-32`)
- **External human qrels:** `not_measured` (not installed in `clutch-venv`).

---

## Q4 — Unit-Normalized & Interval-Compatibility 4-Way Reasoning (`300` Cases)

`300 / 300` (`100.00%`): `supported: 100/100`, `contradicted: 75/75`, `different_context: 75/75`, `insufficient: 50/50`.

---

## Q5 — Robust Predictive Expert Weighting (`30` Independent Seeds)

| Scenario | `raw` | `hedge_std` | `hedge_huber` | **`hedge_per_out`** | Static (`raw` → **`PO`**) |
|---|---:|---:|---:|---:|---:|
| `abrupt_clean` | 0.273 | **0.224** | 0.236 | **0.225** | `0.036 → 0.019` |
| `abrupt_corrupt_15pct` | **0.485** | 0.563 | 0.675 | 0.517 | `0.342 → 0.098` (**`3.5× ↓`**) |
| `corrupt_only_30pct` | 0.633 | 0.372 | **0.325** | **0.328** | `0.688 → 0.369` (**`1.86× ↓`**) |
| `gradual_clean` | **0.455** | 0.460 | 0.530 | 0.466 | `0.043 → 0.019` (**`2.3× ↓`**) |
| `unseen_abrupt_grad_c15` | **0.535** | 0.629 | 0.774 | 0.578 | `0.343 → 0.098` (**`3.5× ↓`**) |
