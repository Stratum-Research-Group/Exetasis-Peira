# Research Round 25 — Out-of-Sample `(α, p)` Calibration, One-Step Error Covariance Decomposition, 10M Hardware VRAM Crossover, Linguistic Variation Verifier, & Meta-Controller

- **Script:** `research_round25.py`
- **Base Commit:** `d4206113325f8d07144265e737d4cb26ccf1ffc1`
- **Artifact:** `runs_v3/research_round25/results.json`
- **Results SHA-256:** `cf2c68f268629f538d6811fee55d065873248bc9a67b636ab5132300a3eff2de`
- **Runtime:** `485.53 s` (RTX 5060 Ti `sm_120`, `torch 2.15.0+cu132`, `triton 3.9.0`)

---

## Executive Summary

| Question | Key Finding | Verdict |
|---|---|---|
| **Q1** Out-of-sample reproduction of `6` **fixed** `(α, p)` configs (stable `logaddexp`, **no refitting**) | **`uniform_1_over_12` (`α = 1/12, p = 1`)** slashes `log10-RMSE` on brand-new `D = 12 f32` models **`28.3%`** (`0.5051 → 0.3620`) and brand-new `D = 16 f32` models **`42.7%`** (`0.5560 → 0.3187`). `joint_calibration (0.10593, 0.68423)` reaches **`0.3505`** (`D=12`) and **`0.3171`** (`D=16`). **`new_D12_f64`**: all configs sit at **`5.50–5.95`** (honest negative: `float64` fixed-point residual vastly exceeds `eps_f64`). | **Reproduced cleanly** on `float32` (`D=12` & `D=16`); `float64` failure exposes solver-residual gap. |
| **Q2** Empirical one-step reconstruction error covariance (`D=12 & D=16`) | Pure IEEE-754 representation rounding gives **`α_emp = 0.0441` (`D=12`) / `0.0455` (`D=16`)**. Fixed-`k` Cayley inverse solve gives **`0.2568` / `0.2730`**. Full adaptive fixed-point inversion shows rare **rank-1 non-convergence outliers** (`eff_rank = 1.00`, `α_emp = 1.24e7 / 3.09e6`, `lag1 = 0.000`). | Quantifies exact IEEE-754 rounding factor and exposes rare rank-1 fixed-point outliers. |
| **Q3** Hardware VRAM-crossover benchmark (`N = 1M → 10M, d = 384`) | **`block32_int4_triton` (`218 B/v`)** delivers a **`7.06×–7.16×` latency speedup** AND **`7.05×` VRAM savings** at every size from `1M` to `8M`, and runs **`N = 10,000,000` in `2.18 GB` (`5.380 ms`)** where `FP32` (`15.36 GB`) hits **CUDA OOM**. | Full bandwidth-limited hardware advantage demonstrated through **10M** vectors. |
| **Q4** Natural linguistic variation verifier (`250` unique pairs, passive/synonyms/context/conditional/contradictory) | `literal_exact`: `P = 0.000, R = 0.000, FAR = 0.667`. `token_overlap`: `P = 0.250, R = 0.500, FAR = 1.000`. **`normalized_svo`**: **`P = 1.000, R = 0.500, FAR = 0.000`**. Pretrained NLI: `not_measured` (`transformers` not installed). | Zero false accepts; `R = 0.500` because `"In float64 runs,"` tripped the conditional flag. |
| **Q5** Meta-controller vs fixed detectors vs oracle (`20` seeds, unseen `gradual_corrupt15`) | Beats `orig_decay` on `4 / 5` regimes and tracks within `~0.07–0.09` of oracle on `abrupt_corrupt_15pct` (`0.506` vs `0.435`), `gradual_clean` (`0.525` vs `0.441`), and `unseen_gradual_corrupt15` (`0.643` vs `0.562`). Lags on `corrupt_only_30pct` (`0.582` vs `hyb = 0.288`). | Promising adaptive switching; spike baseline absorbed persistent 30% flips. |

---

## Q1 — Independent Out-of-Sample Reproduction of 6 Fixed `(α, p)` Configs

Exact numerically stable formula (no `u > 10^6` shortcut, zero refitting):

\[
\log E_{\alpha,p}(V) = \frac{1}{2}\left[\log(\alpha V) - \frac{1}{p}\operatorname{logaddexp}\bigl(0,\; p(\log(\alpha V) - \log(2R^2))\bigr)\right].
\]

| Cohort | `orig_rational` `(1, 1)` | `r24_best` `(1, 0.5)` | `ext_exponent` `(1, 0.129)` | **`uniform_1_over_12`** `(1/12, 1)` | **`indep_cal_rational`** `(0.10471, 1)` | **`joint_calibration`** `(0.10593, 0.68423)` |
|---|---:|---:|---:|---:|---:|---:|
| `new_D12_f32` (`12` models) | 0.5051 | 0.4948 | 0.4225 | **0.3620** | **0.3514** | **0.3505** |
| `new_D16_f32` (`8` models) | 0.5560 | 0.5467 | 0.4518 | **0.3187** | **0.3183** | **0.3171** |
| `new_D12_f64` (`8` models) | 5.5000 | 5.5004 | 5.5397 | 5.9538 | 5.9119 | 5.9098 |

All individual trajectory measurements are retained inside `runs_v3/research_round25/results.json`.

---

## Q2 — Empirical One-Step Reconstruction Error Covariance

Ratio `α_emp = tr(Q_emp) / (eps_f32 * R)^2` over `2,000` steps:

| Dim | `repr_only` | `fixed_k_solve` | `full_adaptive_fp` | Eff. Rank (`adap`) | Lag-1 Autocorr (`adap`) |
|---|---:|---:|---:|---:|---:|
| `D = 12` | **0.0441** | 0.2568 | `1.239e+07` | `1.00 / 12` | `+0.000` |
| `D = 16` | **0.0455** | 0.2730 | `3.093e+06` | `1.00 / 16` | `-0.000` |

Rare rank-1 fixed-point non-convergence outliers dominate `E[||η||^2]` in the full adaptive loop, while the bulk representation rounding factor sits stably at `0.044–0.046` across both dimensions.

---

## Q3 — Hardware VRAM-Crossover Benchmark (`N = 1M → 10M, d = 384`)

| `N` | `FP32` Status | `FP32` VRAM | `FP32` Med (ms) | `b32_INT4` VRAM | `b32_INT4` Med (ms) | Speedup |
|---:|:---:|---:|---:|---:|---:|---:|
| `1,000,000` | OK | 1.54 GB | 3.880 | **0.22 GB** | **0.543** | **`7.15×`** |
| `2,000,000` | OK | 3.07 GB | 7.688 | **0.44 GB** | **1.074** | **`7.16×`** |
| `4,000,000` | OK | 6.14 GB | 15.313 | **0.87 GB** | **2.168** | **`7.06×`** |
| `8,000,000` | OK | 12.29 GB | 30.102 | **1.74 GB** | **4.237** | **`7.10×`** |
| **`10,000,000`** | **OOM** | **15.36 GB** | **OOM** | **2.18 GB** | **5.380** | **∞ (FP32 OOM)** |

(`external_labelled_ir_dataset: not_measured` — not installed in `clutch-venv`.)

---

## Q4 — Natural Linguistic Variation Verifier (`250` Unique Pairs)

| Verifier | Precision | Recall | FAR |
|---|---:|---:|---:|
| `literal_exact` | 0.000 | 0.000 | 0.667 |
| `token_overlap` | 0.250 | 0.500 | 1.000 |
| **`normalized_svo`** | **1.000** | **0.500** | **0.000** |

`normalized_svo` achieves **`FAR = 0.000`** across passive swaps, conditional drops, and contradictory passages. Recall dropped to `0.500` because `"In float64 runs,"` set the same `cond = True` flag as `"If stiff,"` — easily fixed by separating domain-context prepositions (`in`/`under`) from logical conditionals (`if`/`when`).

---

## Q5 — Meta-Controller vs Fixed Detectors vs Oracle (`20` Seeds, All Seeds Retained)

| Scenario | `orig_decay` | `raw_adaptive` | `unsigned_cusum` | `hybrid_cusum_pal` | **`meta_controller`** | Oracle |
|---|---:|---:|---:|---:|---:|---:|
| `abrupt_clean` | 0.794 | 0.271 | **0.227** | 0.663 | 0.441 | 0.227 |
| `abrupt_corrupt_15pct` | 0.785 | **0.435** | 0.641 | 0.867 | 0.506 | 0.435 |
| `corrupt_only_30pct` | 0.428 | 0.592 | 0.314 | **0.288** | 0.582 | 0.288 |
| `gradual_clean` | 0.841 | **0.441** | 1.036 | 1.042 | 0.525 | 0.441 |
| `unseen_gradual_corrupt15` | 0.844 | **0.562** | 1.032 | 1.046 | 0.643 | 0.562 |
