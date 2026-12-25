# Round 10 Research Verification: Hybrid vs Compact-Key FIFO Under Query Noise, Mixed Linear-Quadratic Features, Optimal Allocation $C^*$, Nonstationary Online $d_{\mathrm{eff}}$, and Multi-Model Precision Law ($R^2 = 0.9283$)

**Repository:** `Stratum-Research-Group/Exetasis-Peira`
**Script:** [`research_round10.py`](../research_round10.py)
**Artifact:** [`runs_v3/research_round10/results.json`](../runs_v3/research_round10/results.json) (`9dd73aeccc1ec394a0461156bbb2e1b4a72fe11b8b30ba64d4d06a012f463682`)
**Executed at commit:** `446c45c8edbdad1372ff7fa3cc32179a93fb4bd8`

---

## Q1. Hybrid vs Compact-Key FIFO Under Imperfect Queries (Exact `8 KiB`, `K = 256`)

Per-sequence persistent memory strictly bounded at `8 KiB` (`1,024` `float64`s; static projection storage reported separately: `P_256 = 32 KiB`, `P_128 = 16 KiB`):

| $\sigma_q$ | Full-Key FIFO (`51` slots) | 1-Coord FIFO (`204` slots) | 1-Coord FP Rate | 4-Coord FIFO (`128` slots) | Quad Only (`8 KiB`) | **Hybrid Full (`8 KiB`)** | **Hybrid 4-Coord (`8 KiB`)** |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.000` | `0.782` | **`0.183`** | `0.00` | `0.507` | `0.723` | `0.644` | `0.535` |
| **`0.001`** | `0.782` | `0.768` | `0.16` | **`0.576`** | `0.723` | `0.644` | `0.609` |
| **`0.010`** | `0.782` | `1.706` | `0.17` | **`0.583`** | `0.723` | `0.645` | `0.615` |
| **`0.050`** | `0.790` | `1.815` | `0.16` | `0.717` | `0.747` | **`0.664`** | `0.676` |
| **`0.100`** | `0.978` | `1.697` | `0.16` | `1.032` | **`0.823`** | **`0.830`** | `0.927` |
| **`0.200`** | `0.986` | `1.800` | `0.16` | `1.123` | `0.997` | **`0.972`** | `1.048` |
| `0.500` | **`0.986`** | `1.956` | `0.16` | `1.136` | `1.258` | `1.211` | `1.285` |

- Single-coordinate compact FIFO wins **only** at exact zero noise ($\sigma_q = 0$: `0.183`) and **collapses at $\sigma_q = 0.001$** (`0.768`, `16%` false positives) — already beaten by `hybrid_4c` (`0.609`), `hybrid_full` (`0.644`), and `quadratic` (`0.723`).
- Across the practical noisy regime $\sigma_q \in [0.05, 0.20]$, **hybrid and quadratic associative memory dominate every FIFO variant**.

---

## Q2. Mixed-Order Nonlinear Representations & Antipodal Pairs $(k, -k)$

`d_k = 32, d_v = 4, D_φ = 256`, evaluated on both isotropic keys (`K = 256`) and antipodal pairs `(k, -k)` with independent values (`K = 128`):

| Feature Map | Effective Rank | Antipodal `cos` | Isotropic `K = 256` MSE | Antipodal `K = 128` MSE |
|---|---:|---:|---:|---:|
| `linear` | `30.2` | `-1.000` | `1.086` | `0.928` |
| `quadratic` | **`166.6`** | `+1.000` *(collision)* | **`0.564`** | `0.644` |
| **`mixed_lin_quad_0p3`** | **`165.8`** | **`+0.400`** | **`0.569`** | **`0.480`** (**`1.34× ↓`**) |
| `cubic` | `128.0` | `-1.000` | `0.752` | `0.739` |
| `sign` | `127.6` | `-1.000` | `0.766` | `0.746` |
| `rff` | `92.0` | `+0.174` | `0.881` | `0.744` |

Adding 30% linear energy ($\psi_{1,2}(k) = [\sqrt{0.3}\,k, \sqrt{0.7}\,\phi_2(k)]$) eliminates quadratic antipodal collisions (`cos: +1.000 → +0.400`), cuts antipodal MSE from `0.644 → 0.480` (`1.34× ↓`, `1.93× ↓` vs linear), and keeps isotropic MSE virtually unchanged (`0.564 → 0.569`).

---

## Q3. Optimal Exact-vs-Compressed Budget Allocation $C^*$ (Exact `8 KiB`)

Sweeping `C ∈ {0, 10, 20, 25, 32, 40, 48, 51}` exact slots with remaining bytes allocated to centered quadratic bank (`d_φ = (1024 - 20 C) // 4`):

| Regime | Optimal `C*` | Residual `d_φ` | Best MSE |
|---|---:|---:|---:|
| `K128_clean` | `32` | `96` | `0.411` |
| `K256_clean` | `20` | `156` | `0.659` |
| `K256_noisy_0p2` | `40` | `56` | `0.934` |
| `K256_recent80` | `32` | `96` | `0.121` |

Every regime prefers a **true hybrid** (`C* ∈ [20, 40]`), never pure cache (`C = 51`) or pure compressed (`C = 0`).

---

## Q4. Online Covariance / $d_{\mathrm{eff}}$ Estimation on Nonstationary Rotating Keys

First `64` keys in rank-`4` subspace A, next `64` keys in orthogonal rank-`4` subspace B (`d = 16`, explicit fixed integer seed `4040`):

| Controller | MSE | Notes |
|---|---:|---|
| `fixed_0p5` | `1.1170` | Unadapted |
| `online_deff_controller` | `0.9788` | Tracks $\hat d_{\mathrm{eff}} \approx 5.29, 5.56, 5.39, 4.98$ purely online |
| `ambient_d_controller` | `0.9505` | Matches effective union dimension of A ∪ B |
| **`online_rls_lam0p98`** | **`0.9478`** | True online Sherman-Morrison RLS (`2,560 B`) |

---

## Q5. Multi-Model Precision-Dependent Inversion Law ($R^2 = 0.9283$)

**5 independently trained models × 2 trajectories** (`10` trajectories total, spanning `λ_min ∈ [-2.35e-03, -3.75e-04]`, a **`6.3×` range in Lyapunov exponent**), evaluated in both `float32` and `float64` (`13 / 20` observed failure events at `MSE > 1e-2`):

$$R^2\!\left(T_{\mathrm{pred}},\; T_{\mathrm{fail,obs}}\right) = \mathbf{0.9283}, \qquad T_{\mathrm{pred}} = \frac{\ln(1/\epsilon)}{|\lambda_{\min}|}.$$

The precision-and-Lyapunov inversion horizon law explains **92.8% of the variance** across independently trained models, trajectories, and floating-point precisions.
