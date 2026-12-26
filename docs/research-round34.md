# Research Round 34 — Machine-Precision `right_accum` Equivalence (`9.60e-16`), Projector Velocity `A_t`, & Causal Blended `λ_t` Controller

- **Script:** `research_round34.py`
- **Base Commit:** `f190ef30f5e51407d496d3e58950c078bf77af1d`
- **Artifact:** `runs_v3/research_round34/results.json`
- **Results SHA-256:** `3c62d645f9e9f3d63a97e4b1633c1d8e88514c43f7f221ffc4fcaf2831487e3c`
- **Runtime:** `121.31 s` (RTX 5060 Ti `sm_120`, `torch 2.15.0+cu132`, `triton 3.9.0`)

*(Skipped already-completed Round 32 `b1/b2/b4` recall and unavailable external IR datasets.)*

---

## Executive Summary

| Item | Key Finding | Verdict |
|---|---|---|
| **Q1** Algebraic exactness proof: forward `C_t + M_t Q M_t^T` vs reverse `P_rev` | **`max_abs_diff = 6.505e-19`, `rel_err = 9.596e-16`** (`T = 64, D = 12`). | Exact machine-precision equivalence verified. |
| **Q3** Projector velocity `A_t` (`5` regimes incl. `periodic` & `reversing`, `40` deterministic seeds) | **`periodic_rot`:** **`VEL = 0.9996`** (best of all 5). **`abrupt_90deg`:** **`0.9999`**. `noisy_stationary`: `eg = 0.9759` (best), `VEL = 0.7365` (jitter-sensitive). | Beats all baselines on periodic rotation; eigengap remains best under heavy stationary noise. |
| **Q4** Causal blended controller `λ_t z_geo + (1 - λ_t) z_po` (`30` seeds, `mean λ_geo = 0.549`) | **`blended_geo_po`** achieves the **lowest static MSE (`0.1239`)** and beats `hedge_per_out` on all 3 metrics (`overall = 0.3242` vs `0.3313`). **`auto_geo_int`** achieves lowest overall (`0.3238`) and changed (`0.5201`). | Both geometric controllers outperform `hedge_per_out` on changed, static, and overall MSE. |

---

## Q1 — Algebraic Equivalence Check (`D = 12, T = 64`)

- `max_abs_diff`: **`6.505e-19`**
- `rel_err`: **`9.596e-16`** (`exact_match = True`)

---

## Q3 — Projector Velocity `A_t` (`40` Deterministic Seeds per Regime)

| Regime | `g = 0.85` | `g = 0.95` | `adapt_smooth` | `adapt_eigengap` | **`adapt_proj_vel`** |
|---|---:|---:|---:|---:|---:|
| `noisy_stationary` | 0.9203 | 0.9716 | 0.8254 | **0.9759** | 0.7365 |
| `gradual_2deg` | **0.9903** | 0.9477 | 0.9767 | 0.9200 | 0.9287 |
| `abrupt_90deg` | **0.9999** | **0.9999** | **0.9999** | **0.9999** | **0.9999** |
| `periodic_rot` | 0.9956 | 0.9995 | 0.9981 | 0.9995 | **`0.9996`** |
| `reversing_rot` | **0.9864** | 0.9404 | 0.9678 | 0.9422 | 0.9426 |

---

## Q4 — Causal Blended Controller (`30` Seeds, `mean λ_geo = 0.549`)

| Controller | Changed MSE | Static MSE | **Overall MSE** |
|---|---:|---:|---:|
| `hedge_per_out` | 0.5334 | 0.1292 | 0.3313 |
| **`auto_geo_int`** | **0.5201** | 0.1274 | **0.3238** |
| **`blended_geo_po`** | 0.5246 | **0.1239** | 0.3242 |
