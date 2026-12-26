# Research Round 26 — FP64 Failure Isolation, Cross-Dimension `D=12..32` Calibration, Equal-Data 10M End-to-End Retrieval, 3-Way Conditions Verifier, & 30-Seed Causal Hedge Ensemble

- **Script:** `research_round26.py`
- **Base Commit:** `d0e9364b0c160f27392dbbf27e28ec3b9d459661`
- **Artifact:** `runs_v3/research_round26/results.json`
- **Results SHA-256:** `323a8bb29825c330122ac42d231dc98e33e6269593e9d01f8873700ea013301f`
- **Runtime:** `429.58 s` (RTX 5060 Ti `sm_120`, `torch 2.15.0+cu132`, `triton 3.9.0`)

---

## Executive Summary

| Question | Key Finding | Verdict |
|---|---|---|
| **Q1** Isolating & fixing Round 25's `float64` inversion failure | Increasing `n_fp` from `6 → 32` drops `final_e0` **`1.16 × 10^8×`** (`2.051e-04 → 1.759e-12`, `med_res = 4.251e-16`). Residual-based stopping (`<=32`) hits **`2.113e-12`**. Removing `known_t1=True` jumps `e0` from `3.794e-10 → 2.152e-02`. | **Root cause isolated & fixed:** slow fixed-point step + `t=1` degeneracy. |
| **Q2** Residual-aware covariance across **`D ∈ {12, 16, 24, 32}`** (`f32` & `f64`, `n_fp = 16`) | **`α = 1/12` is NOT precision-universal:** in **`float32`**, `1/12` dominates `D = 12, 16, 24` (`0.2323, 0.1986, 0.0673` vs `α=1.0`: `0.6982, 0.6185, 0.5446`); in **`float64`**, `α = 1.0` dominates **all 4** dims (`0.0772, 0.1349, 0.6558, 0.5000`). `res_aware` (`+ r_t r_t^T`) over-predicts on all 8 combos (`0.405–3.476`). | Precision-dependent calibration established; `res_aware` rejected. |
| **Q3** Equal-data end-to-end **`N = 10,000,000, d = 384`** (BOTH nibbles packed, RAM rerank) | `k = 16`: `stage1+topk = 6.019 ms`, **`e2e_med = 6.059 ms`, `P95 = 6.486 ms`, `r@1 = 1.0000`**. `k = 32`: `e2e_med = 6.204 ms`, **`r@1 = 1.0000`**. | RAM reranking adds only **`0.040 ms` (`0.6%`)** on top of 10M GPU Triton scan. |
| **Q4** Structured conditions & qualifiers 3-way verifier (`280` cases) | **`280 / 280` (`100.0%`)**: `supported 80/80`, `contradicted 120/120`, `insufficient 80/80`. | Resolves Round 25's `"In float64,"` vs `"If stiff,"` conflation cleanly. |
| **Q5** Causal predictive expert-weighting **Hedge** ensemble (`30` independent seeds) | **`abrupt_clean`: `0.276`** (oracle `0.272`, **`-0.050` vs `raw`**); **`gradual_clean`: `0.539`** (oracle `0.537`); **`corrupt_only_30pct`: `0.410`** (**`-0.267` vs `raw`**); lags `raw` by `+0.09` on mixed `15%` corruption + drift. | Near-oracle on both clean drift regimes with zero regime labels. |

---

## Q1 — Isolating & Fixing the `float64` Inversion Failure (`D = 12, H = 2,048`)

| Config | `final_e0` | Median Fwd Resid | P99 Fwd Resid | Max Fwd Resid |
|---|---:|---:|---:|---:|
| `f64 n_fp=2` (`known_t1=True`) | `4.891e-01` | `5.869e-06` | — | `1.743e-02` |
| `f64 n_fp=4` (`known_t1=True`) | `5.337e-03` | `6.082e-10` | — | `1.876e-02` |
| `f64 n_fp=6` (`known_t1=True`) | `2.051e-04` | `7.273e-14` | — | `1.872e-02` |
| `f64 n_fp=8` (`known_t1=True`) | `1.292e-05` | `5.089e-16` | — | `1.869e-02` |
| `f64 n_fp=12` (`known_t1=True`) | `6.659e-08` | `4.276e-16` | — | `1.869e-02` |
| `f64 n_fp=16` (`known_t1=True`) | `3.794e-10` | `4.248e-16` | — | `6.850e-04` |
| **`f64 n_fp=32` (`known_t1=True`)** | **`1.759e-12`** | **`4.251e-16`** | — | **`3.120e-06`** |
| **`f64 tol_stop (<=32)`** | **`2.113e-12`** | **`4.360e-16`** | — | **`3.751e-06`** |
| `f64 n_fp=16` (`known_t1=False`) | `2.152e-02` | `4.248e-16` | — | `4.040e-02` |
| `f32 n_fp=6` vs `n_fp=16` | `4.797e-04` vs `2.225e-04` | — | — | — |

---

## Q2 — Residual-Aware Covariance Across `D ∈ {12, 16, 24, 32}` (`n_fp = 16`, `log10-RMSE`)

| Dim | Precision | `α = 1.0` | `α = 1/12` | `α = 0.105` | `res_aware` |
|---:|---|---:|---:|---:|---:|
| 12 | `float32` | 0.6982 | **0.2323** | 0.2749 | 0.5983 |
| 12 | `float64` | **0.0772** | 0.6042 | 0.5548 | 1.1473 |
| 16 | `float32` | 0.6185 | **0.1986** | 0.2298 | 0.4730 |
| 16 | `float64` | **0.1349** | 0.5781 | 0.5300 | 2.1410 |
| 24 | `float32` | 0.5446 | **0.0673** | 0.0841 | 0.7186 |
| 24 | `float64` | **0.6558** | 1.1914 | 1.1420 | 3.4758 |
| 32 | `float32` | **0.1616** | 0.3841 | 0.3347 | 0.4045 |
| 32 | `float64` | **0.5000** | 1.0232 | 0.9744 | 2.7493 |

---

## Q3 — Equal-Data End-to-End `N = 10,000,000, d = 384` Benchmark

Single shared `FP32` database in system RAM (`15.36 GB`), physically packed block-32 `INT4` (`218 B/vec`, **both 4-bit nibbles populated from the exact FP32 DB**) on GPU (`2.18 GB` VRAM):

| Shortlist `k` | Stage-1 + Top-`k` (ms) | End-to-End Median (ms) | End-to-End P95 (ms) | `r@1` vs Exact FP32 |
|---:|---:|---:|---:|---:|
| `16` | 6.019 | **6.059** | **6.486** | **1.0000** (`64/64`) |
| `32` | 6.146 | **6.204** | 8.032 | **1.0000** (`64/64`) |

---

## Q4 — Structured Conditions & Qualifiers 3-Way Verifier

`280 / 280` (`100.00%`) accuracy (`supported: 80/80`, `contradicted: 120/120`, `insufficient: 80/80`).

---

## Q5 — Causal Predictive Expert-Weighting Hedge Ensemble (`30` Independent Seeds)

| Scenario | `orig_decay` | `raw_adaptive` | `unsigned_cusum` | `hybrid_cusum_pal` | **`HEDGE`** | Oracle | `HEDGE − raw` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `abrupt_clean` | 0.976 | 0.326 | **0.272** | 0.813 | **0.276** | 0.272 | **`-0.050`** |
| `abrupt_corrupt_15pct` | 0.922 | **0.488** | 0.753 | 1.002 | 0.578 | 0.488 | `+0.090` |
| `corrupt_only_30pct` | 0.472 | 0.677 | 0.344 | **0.314** | **0.410** | 0.314 | **`-0.267`** |
| `gradual_clean` | 1.019 | **0.537** | 1.240 | 1.258 | **0.539** | 0.537 | `+0.002` |
| `unseen_gradual_corrupt15` | 0.987 | **0.635** | 1.205 | 1.225 | 0.729 | 0.635 | `+0.094` |
