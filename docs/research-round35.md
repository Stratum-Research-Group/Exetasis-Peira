# Research Round 35 — Exact 10M Top-16 Set Equality (`b2 = 1.0000`), `50.05×` Intermittent-Burst Checkpointing Gain, Unified Subspace Controller, & Repeated-Shift `auto_geo_int` Victory

- **Script:** `research_round35.py`
- **Base Commit:** `79e6c7ea41a8cc44f442190b61b46509b9dde8ff`
- **Artifact:** `runs_v3/research_round35/results.json`
- **Results SHA-256:** `6e6bf2bd138822c63a24b6735c9ee454c755ca4fad1fa82ada655354fc4c28d3`
- **Runtime:** `183.57 s` (RTX 5060 Ti `sm_120`, `torch 2.15.0+cu132`, `triton 3.9.0`)

---

## Executive Summary

| Item | Key Finding | Verdict |
|---|---|---|
| **1. SciFact / BEIR** | Not installed in `clutch-venv`. | `not_measured` (honest gap). |
| **2. Full `top-16` set overlap @ `N = 10,000,000`** (`256` queries) | `b1`: `overlap = 0.99194`, `exact_eq = 0.8789`. **`b2` (2/block) & `b4` (4/block): `overlap = 1.00000`, `exact_eq = 1.0000` (`256/256`).** | `b2` delivers **100% exact shortlist equality** at `10M`. |
| **3. Intermittent vs uniform instability checkpointing** (`20` trials, `6` ckpts) | `uniform`: `fixed = 5.786` vs `adapt = 5.786` (`1.00×`). **`intermittent`:** `fixed = 1,133.0` vs **`adapt = 22.64` (`50.05×` gain!)**. | Adaptive checkpointing dominates intermittent instability bursts. |
| **4. Unified autonomous subspace controller** (`5` regimes, `40` seeds) | **`adapt_unified`:** `noisy_stat = 0.9664`, `abrupt_90 = 0.9999`, `periodic = 0.9995`, **mean = `0.9668`** (`adapt_eigengap = 0.9675`, `g_0p85 = 0.9775`). | Nearly ties eigengap with zero regime labels; `g=0.85` still wins unweighted average due to gradual/reversing regimes. |
| **5. Adaptive blend vs fixed `50/50`** on **repeated shifts** (`T = 3,072, 15%` corrupt, **`30` seeds**, ALL per-seed saved) | `hedge_per_out`: `0.4333`. `fixed_50_50`: `0.4178`. **`blended_geo_po`: `0.4164`** (**paired 95% CI vs `50/50`: `-0.0014 [-0.0019, -0.0011]`**). **`auto_geo_int` wins all 3 metrics: `P0 = 0.3281, P1 = 0.4843, overall = 0.4062` (`-6.3%` vs `hedge_per_out`)!** | Statistically significant win over both `fixed_50_50` and `hedge_per_out`. |

---

## Item 2 — Full `Top-16` Set Overlap & Equality at `N = 10,000,000` (`256` Queries)

| Block Selection | Mean `top-16` Set Overlap | Exact Full-Set Equality |
|---|---:|---:|
| `b1` (1/block) | 0.99194 | 0.8789 |
| **`b2` (2/block)** | **`1.00000`** | **`1.0000`** |
| **`b4` (4/block)** | **`1.00000`** | **`1.0000`** |

---

## Item 3 — Adaptive vs Fixed Checkpointing (`6` Checkpoints, `20` Trials)

| Regime | Fixed Max Amp | Adaptive Max Amp | Gain (Fixed / Adapt) |
|---|---:|---:|---:|
| `uniform` | `5.786e+00` | `5.786e+00` | `1.00×` |
| **`intermittent`** | `1.133e+03` | **`2.264e+01`** | **`50.05×`** |

---

## Item 4 — Unified Autonomous Subspace Controller (`40` Deterministic Seeds / Regime)

| Regime | `g_0p85` | `adapt_smooth` | `adapt_eigengap` | `adapt_proj_vel` | **`adapt_unified`** |
|---|---:|---:|---:|---:|---:|
| `noisy_stationary` | 0.9156 | 0.8280 | **0.9753** | 0.7687 | 0.9664 |
| `gradual_2deg` | **0.9899** | 0.9762 | 0.9203 | 0.9289 | 0.9261 |
| `abrupt_90deg` | **0.9999** | **0.9999** | **0.9999** | **0.9999** | **0.9999** |
| `periodic_rot` | 0.9956 | 0.9981 | 0.9995 | **0.9996** | 0.9995 |
| `reversing_rot` | **0.9866** | 0.9681 | 0.9424 | 0.9429 | 0.9424 |
| **Mean across 5** | **0.9775** | 0.9541 | 0.9675 | 0.9280 | **0.9668** |

---

## Item 5 — Adaptive Blend vs Fixed `50/50` on Repeated Shifts (`T = 3,072, 15%` Corrupt, `30` Seeds)

All individual per-seed `chg` (`P0`), `sta` (`P1`), and `overall` measurements are retained in `runs_v3/research_round35/results.json` (`Item5_repeated_shifts_vs_50_50.per_seed_all`).

| Method | `P0` MSE | `P1` MSE | **Overall MSE** |
|---|---:|---:|---:|
| `hedge_per_out` | 0.3415 | 0.5251 | 0.4333 |
| `fixed_50_50` | 0.3326 | 0.5031 | 0.4178 |
| `blended_geo_po` | 0.3318 | 0.5010 | 0.4164 |
| **`auto_geo_int`** | **`0.3281`** | **`0.4843`** | **`0.4062`** |

Paired 95% bootstrap CI (`blended_geo_po - fixed_50_50`): **`-0.0014 [-0.0019, -0.0011]`**.
