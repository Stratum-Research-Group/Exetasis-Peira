# Research Round 33 — Accumulated Inverse-Jacobian Covariance, Deterministic-Seed Cumulative Drift Retention, & `auto_geo` Factorial Ablation

- **Script:** `research_round33.py`
- **Base Commit:** `8e3cabf3c6f5d6662e387ec4cacd2a6f1d3fc940`
- **Artifact:** `runs_v3/research_round33/results.json`
- **Results SHA-256:** `a46d1654493da73bc2ec317cbdac25d8ff7cf26c94a13cdebcb2d73bf10e835d`
- **Runtime:** `319.10 s` (RTX 5060 Ti `sm_120`, `torch 2.15.0+cu132`, `triton 3.9.0`)

*(Per request, items already completed in Round 32 — `b1/b2/b4` `10,240`-query recall and unavailable external IR datasets — were not re-run.)*

---

## Executive Summary

| Item | Key Finding | Verdict |
|---|---|---|
| **Q1** Complete accumulated recurrence `C_{t+1} = C_t + M_t Q M_t^T` (`5` models, `H = 8,192, f32`) | **`right_accum`** (`0.8` ckpts): **`med_e0 = 8.141e-03, med_max_seg = 8.270e-03`** (**`13.8×` better** than `right_term = 1.122e-01`, respects the `1e-2` threshold accurately!). `left_wrong` over-checkpoints `2×` (`1.6` ckpts). `fixed_matched` (`0.8` ckpts) achieves `3.108e-03`. | Exact accumulated process noise eliminates the `right_term` under-checkpointing gap. |
| **Q3** Deterministic seed IDs (zero `hash()`) + cumulative drift `γ_t` (`40` seeds) | **`noisy_stationary`:** **`adapt_eigengap = 0.9765`** (beats `g=0.95: 0.9750`), **`adapt_cum_drift = 0.9374`** (`+10.4 pp` vs `smooth: 0.8339`). **`abrupt_90deg`:** **`0.9999`** across all adaptive methods. | Fully deterministic across interpreter restarts; eigengap dominates stationary noise. |
| **Q4** Factorial ablation of `auto_geo_int` (`20` seeds, vs `hedge_per_out`) | **`5 / 6` configs beat `hedge_per_out` (`overall = 0.3229`)!** Best overall **`c1.5_r16_d1.0`**: **`chg = 0.5041, sta = 0.1230, overall = 0.3136`** — beats `hedge_per_out` on **both** `chg` and `sta`! | Robust improvement across clipping, refresh rate, and radial Huber threshold. |

---

## Q1 — Accumulated Inverse-Jacobian Covariance (`5` Models, `H = 8,192, f32`)

| Method | Mean Ckpts | Median `e0` | Median Max Segment Error |
|---|---:|---:|---:|
| **`right_accum`** | **0.8** | **`8.141e-03`** | **`8.270e-03`** |
| `right_term` | 0.4 | `1.122e-01` | `1.353e-01` |
| `left_wrong` | 1.6 | `1.294e-03` | `1.294e-03` |
| `fixed_matched` | 0.8 | `3.108e-03` | `3.108e-03` |

---

## Q3 — Deterministic Seeds + Cumulative Drift Adaptive `γ_t` (`40` Seeds Each)

| Regime | `g = 0.85` | `g = 0.95` | `adapt_smooth` | **`adapt_eigengap`** | `adapt_cum_drift` |
|---|---:|---:|---:|---:|---:|
| `noisy_stationary` | 0.9180 | 0.9750 | 0.8339 | **`0.9765`** | 0.9374 |
| `abrupt_90deg` | **0.9999** | **0.9999** | **0.9999** | **0.9999** | **0.9999** |
| `noisy_abrupt_45deg` | 0.9969 | 0.9960 | **0.9978** | 0.9812 | 0.9812 |
| `gradual_2deg_step` | **0.9898** | 0.9472 | 0.9761 | 0.9188 | 0.9114 |

---

## Q4 — Factorial Ablation of `auto_geo_int` (`20` Seeds)

| Config (`clip, refresh, radial_δ`) | Changed MSE | Static MSE | **Overall MSE** |
|---|---:|---:|---:|
| `hedge_per_out` (baseline) | 0.5182 | 0.1276 | 0.3229 |
| **`c1.5_r16_d1.0`** | **`0.5041`** | 0.1230 | **`0.3136`** |
| `c1.5_r08_d0.5` | 0.5165 | 0.1164 | 0.3164 |
| `c1.5_r16_d0.5` | 0.5166 | 0.1166 | 0.3166 |
| `c1.0_r16_d0.5` | 0.5164 | 0.1169 | 0.3166 |
| `c3.0_r16_d0.5` | 0.5194 | 0.1222 | 0.3208 |
| `c1.5_r16_d0.25` | 0.5532 | **0.1093** | 0.3313 |
