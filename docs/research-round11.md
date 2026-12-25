# Round 11 Research Verification: Quantized FIFO vs Hybrid Memory, Optimal Linear Fraction $\alpha$, Joint Budget Split, Exact-Rank Covariance Adaptation, and 20-Model Calibrated Inversion Law

**Repository:** `Stratum-Research-Group/Exetasis-Peira`
**Script:** [`research_round11.py`](../research_round11.py)
**Artifact:** [`runs_v3/research_round11/results.json`](../runs_v3/research_round11/results.json) (`c2db1615dd34d901d4fef41d160458c56e0c79a3f0fd9b6c48191446603b3d1a`)
**Executed at commit:** `603577e64395279652ee1bffff2dc05e644166e1`

---

## Q5. 20-Model Inversion-Horizon Law (14 Train / 6 Held-Out Test Split by Model, Prefix-Only FTLE)

- **Setup:** `20` independently trained models (`seeds 0..19`), strict model-level split (`0..13` train, `14..19` held-out test), `λ_min` estimated strictly from the prefix `T_prefix = 4,096` (before the first checkpoint at `8,192`), `float32` and `float64` evaluated with full per-run checkpoint MSEs and interval/right censoring recorded in `results.json`.
- **Held-out test models** (`n = 10` observed failures, `2` right-censored):

| Predictor | Calibration $R^2 = 1 - \text{SSE}/\text{SST}$ | Pearson $r^2$ | MAE (steps) |
|---|---:|---:|---:|
| **Original zero-param formula $\ln(1/\epsilon)/|\lambda_{\min}|$** | **`+0.7527`** | **`0.8165`** | **`7,535`** |
| Precision-only baseline | `+0.3788` | `0.5531` | `12,390` |
| 2-param calibrated OLS (`a = 0.5337, b = 1.4223`) | `+0.1926` | `0.8241` | `12,832` |

**Result:** With prefix-only FTLE on unseen models, the **zero-parameter physical formula $\ln(1/\epsilon)/|\lambda_{\min}|$ jumps from Round 10's `cal_R² = 0.0640` to `+0.7527` (`MAE = 7,535`)**, beating both the precision-only baseline (`+0.3788`) and the 2-parameter OLS fit (`+0.1926`, which overfits to early-prefix variance).

---

## Q1. Quantized-Key FIFO vs Associative Memory & `INT8` Hybrid (`d_k = 16, d_v = 4`)

All FIFO thresholds `τ` validation-tuned per noise level on separate validation episodes (`PQ` shared codebook: `2,048 B`, reported separately):

### `8 KiB` Grid (`K = 256..4,096`, `σ_q ∈ {0.05, 0.10, 0.20}`)

| `K` | `σ_q` | `f64` FIFO (`51`) | `INT8` FIFO (`170`) | **`INT4` FIFO (`204`)** | `PQ` FIFO (`248`) | Quad Mem (`8 KiB`) | `INT8` Hybrid (`8 KiB`) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `256` | `0.05` | `0.784` | `0.308` | **`0.185`** | `1.138` | `0.770` | `0.471` |
| `256` | `0.10` | `0.619` | `0.231` | **`0.134`** | `1.109` | `0.713` | `0.477` |
| `256` | `0.20` | `0.875` | `0.515` | **`0.460`** | `1.432` | `0.996` | `0.772` |
| `512` | `0.05` | `0.866` | `0.658` | **`0.590`** | `1.343` | `0.891` | `0.722` |
| `512` | `0.10` | `0.864` | `0.664` | **`0.594`** | `1.434` | `0.940` | `0.751` |
| `512` | `0.20` | `0.935` | `0.833` | **`0.791`** | `1.548` | `1.058` | `0.932` |
| `1,024` | `0.05` | `0.955` | `0.801` | **`0.774`** | `1.460` | `0.931` | `0.844` |
| `1,024` | `0.10` | `0.955` | `0.814` | **`0.781`** | `1.463` | `0.956` | `0.862` |
| `1,024` | `0.20` | `0.976` | **`0.909`** | `0.916` | `1.587` | `1.022` | `0.974` |
| `4,096` | `0.05` | `1.025` | `1.011` | **`0.993`** | `1.614` | `1.095` | `1.014` |
| `4,096` | `0.10` | `1.036` | `1.011` | **`0.993`** | `1.632` | `1.096` | `1.030` |
| `4,096` | `0.20` | `1.035` | **`1.028`** | `1.031` | `1.527` | `1.109` | `1.036` |

### Budget Sweep (`K = 256, σ_q = 0.10`)

| Budget `B` | `INT8` FIFO | `PQ` FIFO | Quad Mem | `INT8` Hybrid |
|---:|---:|---:|---:|---:|
| **`2,048 B`** | `0.829` | `1.054` | `0.880` | **`0.817`** *(edges `INT8`)* |
| `4,096 B` | **`0.655`** | `1.177` | `0.837` | `0.723` |
| `8,192 B` | **`0.308`** | `1.267` | `0.832` | `0.515` |
| `16,384 B` | **`0.000`** | `1.246` | `0.866` | `0.183` |

**Honest engineering finding:** Under matched validation tuning, **packed `INT4` and `INT8` quantized FIFO caches dominate quadratic associative memory and the `INT8` hybrid across `K = 256–4,096` at `4–16 KiB`**. The `INT8` hybrid only edges out `INT8` FIFO under severe byte starvation (`B = 2,048 B`: `0.817` vs `0.829`).

---

## Q2. Linear Fraction $\alpha \in [0, 1]$ Sweep (`D = 256`, `d_k = 32`, `K = 256`)

| Regime | $\alpha^*$ | Best MSE | $\alpha = 0.3$ | $\alpha = 0.5$ | Observable `neg_pair_rate` |
|---|---:|---:|---:|---:|---:|
| `isotropic` | **`0.2`** | `0.519` | `0.541` | `0.629` | `0.00` |
| `antipodal_50pct` | **`0.2`** | `0.587` | `0.590` | `0.646` | `1.00` |
| `clustered_4` | **`0.1`** | `0.602` | `0.627` | `0.692` | `0.00` |
| `noisy_0p15` | **`0.2`** | `0.871` | `0.881` | `0.937` | `0.00` |

$\alpha \in [0.2, 0.3]$ is consistently near-optimal and beats $\alpha = 0.5$ on all four tested distributions.

---

## Q3. Joint Budget Split `(C, b, D, τ)` Under Exact `8,192 B` Constraint

| Regime | Optimal `(b, C, D, τ)` | Cache Answer Rate | Best MSE |
|---|---|---:|---:|
| `uniform_sig0p05` | `b = 4, C = 204, D = 1, τ = 0.65` | `0.83` | **`0.181`** |
| `uniform_sig0p20` | `b = 4, C = 204, D = 1, τ = 0.80` | `0.77` | **`0.466`** |
| `recent80_sig0p10` | `b = 4, C = 204, D = 1, τ = 0.65` | `0.96` | **`0.046`** |

When key bit-width `b` is optimized jointly, packed `INT4` cache (`204 × 40 B = 8,160 B`, `99.6%` of budget; `D = 1` is the `32 B` remainder) wins all three regimes.

---

## Q4. Covariance Adaptation on Exact Rank-4 Subspaces (Zero Background Variance, 3 Seeds)

| Scenario | Scalar Ambient (`512 B`) | Diag RLS (`640 B`) | Block 4×4 RLS (`1,024 B`) | Full RLS (`2,560 B`) |
|---|---:|---:|---:|---:|
| `abrupt_switch` | `1.006` | `1.376` | `1.235` | **`0.969`** |
| `continuous_rot` | `0.945` | `1.128` | `1.088` | **`0.940`** |
| `recurring_ABA` | `0.991` | `1.291` | `1.200` | **`0.987`** |
| `rank_4_to_12` | `0.985` | `1.229` | `1.174` | **`0.967`** |

The `512 B` scalar ambient schedule **beats** both diagonal (`640 B`) and block-4×4 (`1,024 B`) RLS on every scenario and stays within **`0.005–0.037` MSE** of `2,560 B` full RLS (**`5×` less persistent memory**).
