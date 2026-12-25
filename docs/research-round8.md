# Round 8 Research Verification: Precision vs Lyapunov Inversion Horizon, Zero-Shortcut Relevance, Analytical Load Control, Distributed Banks, and Fixed-Budget Crossover vs Attention

**Repository:** `Stratum-Research-Group/Exetasis-Peira`
**Script:** [`research_round8.py`](../research_round8.py)
**Artifact:** [`runs_v3/research_round8/results.json`](../runs_v3/research_round8/results.json) (`5befc28ca808c1a64b9e4d58bbaee71a3f1018fa2ab6229bc26989d6b769621b`)
**Executed at commit:** `e206734d5f0c3ff08f3533a03ba32c31ff0b7bbf`

---

## Q1. Arithmetic Precision Determines the Autonomous Inversion Horizon

Same trained model (`m0`), same initial condition `z_0`, full 12-dim periodic-QR FTLE spectrum:
- $\lambda_{\max} = +5.450 \times 10^{-4}$, $\lambda_{\min} = -5.260 \times 10^{-4}$, $\sum_i \lambda_i = -3.709 \times 10^{-4}$.

Predicted critical horizon: $T_{\mathrm{crit}} \approx \ln(1/\epsilon) / |\lambda_{\min}|$:

| Precision | $\epsilon$ | Predicted $T_{\mathrm{crit}}$ | Measured Horizons & Autonomous `fp_16` Inversion MSE |
|---|---:|---:|---|
| `float32` | `1.19e-07` | `30,309` | `8k: 1.77e-08` · `16k: 9.65e-06` · `24k: 1.07e-02` · **`32k: 3.13e+00`** |
| `float64` | `2.22e-16` | `68,525` | `32k: 1.93e-13` · `49k: 9.19e-08` · `57k: 2.30e-06` · **`65k: 3.43e+00`** |
| **`longdouble` (80-bit)** | `1.08e-19` | `83,021` | `49k: 2.94e-14` · **`65k: 7.78e-04`** (**`4,400× ↓` vs `float64`**) |

**Conclusion:** Autonomous inversion failure is governed directly by floating-point precision amplifying along the negative Lyapunov exponent ($\lambda_{\min} \approx -5.26 \times 10^{-4}$/step). Increasing mantissa precision shifts the failure horizon right onto $T_{\mathrm{crit}} = \ln(1/\epsilon)/|\lambda_{\min}|$.

---

## Q2. Memory Relevance With Zero Statistical Shortcuts

All keys and values sampled from **identical isotropic distributions**, randomized write positions, 50% contradiction rate (same key, fresh value later), query revealed only after writing, and untrained heuristics included:

| Method | `L = 16` MSE (cos) | `L = 64` MSE (cos) | `L = 64`, `q_noise = 0.2` |
|---|---|---|---|
| `heuristic_most_recent` | `1.822 (+0.064)` | `1.945 (+0.042)` | — |
| `heuristic_raw_outer` | `0.689 (+0.475)` | `0.907 (+0.268)` | — |
| `delta_rule_fixed_0p5` | `0.656 (+0.460)` | `1.087 (+0.199)` | — |
| **`attention_recency`** | **`0.032 (+0.980)`** | **`0.045 (+0.981)`** | **`0.335 (+0.822)`** |

The near-chance `heuristic_most_recent` (`cos = +0.042`) confirms zero positional/distributional shortcuts.

---

## Q3. Analytical Load-Dependent Controller $\eta_t = \frac{1}{1 + \rho_t}$ on Unseen Loads

Learned MLP controller was trained **only** on `K ∈ {4, 8, 16}` (`ρ ∈ [0.25, 1.0]`). All methods evaluated strictly out-of-distribution on `K ∈ {24..128}` (`d_k = 16`):

| $\rho = K/d$ | `K` | Fixed `1.0` | Fixed `0.5` | **Analytical `1/(1+ρ)`** | Analytical `1/√(1+ρ)` | Learned MLP | Online RLS |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `1.5` | `24` | `0.825` | `0.584` | **`0.540`** | `0.580` | `0.607` | `0.340` |
| `2.0` | `32` | `1.084` | `0.651` | **`0.602`** | `0.681` | `0.688` | `0.484` |
| `3.0` | `48` | `1.240` | `0.766` | **`0.727`** | `0.782` | `0.894` | `0.663` |
| `4.0` | `64` | `1.567` | `0.899` | **`0.778`** | `0.884` | `0.918` | `0.751` |
| `6.0` | `96` | `1.629` | `1.030` | **`0.894`** | `0.977` | `1.030` | `0.864` |
| `8.0` | `128` | `1.697` | `1.072` | **`0.859`** | `0.973` | `0.968` | `0.840` |

**Conclusion:** The zero-parameter analytical controller $\eta_t = 1/(1 + \rho_t)$ **beats fixed `1.0`, fixed `0.5`, `1/√(1+ρ)`, and the learned MLP at every unseen load**, approaching full $O(d^2)$-covariance online RLS within **`0.019` MSE** at $\rho = 8.0$ (`0.859` vs `0.840`).

---

## Q4. Distributed Memory Banks at Constant `8 KiB` Budget (`1,024` `float64`s)

Total persistent memory strictly constant across all architectures (`n_banks × d_v × d_bank = 1,024` floats = `8 KiB`, `d_amb = 64`, `d_v = 4`):

| `K` | 1-Bank Outer (`d=256`) | 1-Bank Delta (`d=256`) | 4-Bank Hashed (`d=64`) | **16-Bank Hashed (`d=16`)** |
|---:|---:|---:|---:|---:|
| `16` | `0.261` | `0.328` | `0.284` | **`0.272`** |
| `32` | `0.480` | `0.380` | `0.311` | **`0.285`** |
| `64` | `0.762` | `0.521` | `0.385` | **`0.322`** |
| `128` | `1.208` | `0.728` | `0.493` | **`0.422`** |
| `256` | `1.458` | `0.934` | `0.649` | **`0.564`** |
| **`512`** | `1.448` | `1.092` | `0.867` | **`0.712`** (**`2.03× ↓`**) |

Sparse top-1 hash routing into **16 independent smaller banks** cuts MSE by **`2.03×`** vs a single outer-product bank and **`1.53×`** vs a single delta bank at **identical `8 KiB` storage**.

---

## Q5. Fixed `8 KiB` Resource-Budget Showdown: Compressed Memory vs Explicit KV Attention

Explicit FIFO KV cache capped at `C_max = 64` pairs (`8 KiB` = `1,024` floats) vs compressed ambient memory (`384 B` = `48` floats, **`21×` smaller**):

| `K` | FIFO Attention (`8 KiB`) MSE (cos) | Optimal Outer (`384 B`) MSE (cos) | Delta `η(ρ)` (`384 B`) MSE (cos) |
|---:|---|---|---|
| `4` | **`0.000 (+1.000)`** | `0.199 (+0.892)` | `0.179 (+0.923)` |
| `16` | **`0.000 (+1.000)`** | `0.598 (+0.624)` | `0.610 (+0.636)` |
| `64` | **`0.000 (+1.000)`** | `0.786 (+0.389)` | `0.817 (+0.370)` |
| `128` | **`0.725 (+0.558)`** | `0.977 (+0.273)` | `0.986 (+0.289)` |
| **`256`** | `1.091 (+0.298)` | **`0.996 (+0.161)`** | **`1.003 (+0.163)`** |
| **`512`** | `1.446 (+0.108)` | **`1.080 (+0.148)`** | **`1.084 (+0.144)`** |
| **`1,024`** | `1.474 (+0.043)` | **`0.953 (+0.114)`** | **`0.957 (+0.092)`** |
| **`2,048`** | `1.366 (+0.071)` | **`0.994 (+0.082)`** | **`0.996 (+0.081)`** |

**Crossover identified:** Explicit FIFO attention dominates while `K ≤ C_max` (`64` pairs). Once `K` exceeds cache capacity by **`~4×` (`K* ≈ 200–256`)**, compressed recurrent memory overtakes explicit attention in MSE **while occupying `21×` less memory** (`384 B` vs `8 KiB`) and avoiding catastrophic FIFO eviction cliffs.
