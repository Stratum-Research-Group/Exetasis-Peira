# Round 5 Research Verification: 65,536-Step Invertibility, Exact `eps=1e-8` SV Monitor, Interference Protection, Decoder Sample Scaling, and Associative KV Recall

**Repository:** `Stratum-Research-Group/Exetasis-Peira`
**Script:** [`research_round5.py`](../research_round5.py)
**Artifact:** [`runs_v3/research_round5/results.json`](../runs_v3/research_round5/results.json) (`f91c5253ddf40ddb93cd091c07c49b4a316cad6d0aa234462fcf6cb881e680d3`)
**Executed at commit:** `87b9b9bf6794fb97fd5acf0912a3dd4042858b29`

---

## Q1. Invertibility of the Actual Accumulated Transformation $U_T$ (`64..65,536` Steps)

By exploiting the exact initial gate $k_0 = \sigma(-\gamma/\tau)$ at the zeroed high-dimensional state boundary ($h_0 = 0$), Round 4's `9.72e-11` reconstruction floor is eliminated completely. Signal MSE (`x_0` recovery) across five methods:

| Horizon `T` | Mean Counter-Rot (`0 B/step`) | Iterative Inverse (`0 B/step`) | Checkpointed `K=1024` (`0.094 B/step`) | Quantized Gate `u8` (`1.0 B/step`) | Exact Gate Replay `f64` (`8.0 B/step`) |
|---:|---:|---:|---:|---:|---:|
| `64` | `3.10e-04` | **`6.32e-30`** (`res=4.0e-14`) | `1.58e-24` | `5.45e-09` | **`5.35e-30`** |
| `256` | `4.44e-02` | **`2.15e-26`** (`res=2.1e-11`) | `4.58e-21` | `1.16e-07` | **`9.38e-29`** |
| `1,024` | `2.13e-01` | **`1.12e-25`** (`res=2.1e-11`) | `3.27e-20` | `2.98e-07` | **`1.21e-27`** |
| `4,096` | `1.86e+00` | **`3.50e-22`** (`res=5.0e-09`) | `3.27e-20` | `2.27e-06` | **`1.42e-26`** |
| `16,384` | `2.07e+00` | **`1.09e-15`** (`res=3.8e-08`) | `3.27e-20` | `5.49e-06` | **`1.88e-25`** |
| **`65,536`** | `1.89e+00` | `1.90e+00` (`res=8.2e-05`, 4 iters) | **`3.27e-20`** | **`2.57e-05`** | **`3.02e-24`** |

**Conclusion:** Clean unfrozen adaptive clutch dynamics preserve the full signal bijectively through **`T = 65,536` steps**. With `0.094 bytes/step` checkpoints, reconstruction holds at **`3.27e-20`**; with `1 byte/step` quantized gate history, **`2.57e-05`**; with `8 bytes/step` exact `float64` gate history, **`3.02e-24`**. Zero-storage iterative inversion (with analytical $k_0$) stays at machine precision through `T = 16,384` (`1.09e-15`) and only diverges at `65,536` when restricted to 4 fixed-point iterations (`res = 8.2e-05`).

---

## Q2. Corrected Exact `O(D)` SV Monitor (`eps = 1e-8`) & $J_{\mathrm{full}}$ vs $J_{\mathrm{signal}}$

### Root Cause of the Round 4 Discrepancy
PyTorch's `F.cosine_similarity(x1, x2, dim=-1, eps=1e-8)` clamps **each norm individually**:
$$\operatorname{cs}(x_1, x_2) = \frac{x_1 \cdot x_2}{\max(\|x_1\|_2, 10^{-8}) \cdot \max(\|x_2\|_2, 10^{-8})}.$$
Updating our monitor's derivative to match this exact piecewise formula eliminates the discrepancy completely:

| Test Point | Monitor $\sigma_{\max}$ | Autograd $\sigma_{\max}$ | Relative Error | Signal Jacobian $J_{\mathrm{signal}}$ Singular Values |
|---|---:|---:|---:|---|
| **`h_h = 0` (initial state)** | **`869431.78`** | **`869431.78`** | **`2.68e-16`** | **`[1.0, 1.0, 1.0, 1.0]`** |
| **Nonzero random state** | **`1.0275187`** | **`1.0275187`** | **`1.73e-15`** | `[1.00822, 1.0, 1.0, 0.995564]` |

This confirms the entire `869,431` spike at step 0 comes from perturbing the nominally zero `h_h`, while the signal-coordinate Jacobian starts at exactly `[1, 1, 1, 1]`.

### 3-Seed Regularization Comparison (`seeds 0, 1, 2`, `L = 32`, `tau = 0.25`)

| Configuration | Median Eval MSE | Median `cond(J32_full)` | Median `cond(J32_sig)` |
|---|---:|---:|---:|
| `unmonitored` | `6.56e-05` | `9.09e+06` | `1.007` |
| `J_full_lam_0p01` | `3.83e-05` | **`1.64e+05` (`55× ↓`)** | `1.001` |
| `J_full_lam_0p5` | `3.83e-05` | **`1.64e+05` (`55× ↓`)** | `1.001` |
| **`J_signal_lam_0p5`** | **`3.57e-05` (`1.84× ↓`)** | `8.63e+06` | `1.003` |

- **Why `λ = 0.01` and `0.5` (and Round 4's `0.5` vs `5.0`) produced identical results:** at `h_h = 0`, the penalty term $(\sigma_+ - \sigma_-)^2 \sim 7.5 \times 10^{11}$ dominates the `~1e-3` MSE loss even at `λ = 0.01`, so Adam takes the exact same scale-invariant step direction away from the `h_h = 0` sensitivity.
- **Signal-specific regularization (`J_signal_lam_0p5`)** achieves the best median MSE (`3.57e-05`) while leaving the nominally-zero `h_h` direction unconstrained (`cond(J32_full) = 8.63e+06`).

---

## Q3. Interference Protection Under Distractor Noise (`L = 1,024`)

Five memory-protection mechanisms trained at `L = 64, σ = 0.05` and evaluated at `L = 1,024`:

| Architecture | `σ = 0.05`, `L = 1,024` MSE (cos) | `σ = 0.15`, `L = 1,024` MSE (cos) |
|---|---|---|
| `unrestricted_additive` | `2.15e+00 (+0.060)` | `1.29e+01 (-0.028)` |
| `separate_read_write` | `8.79e-01 (+0.733)` | `8.06e+01 (+0.209)` |
| `learned_write_gate` | `5.96e-02 (+0.968)` | `5.40e-01 (+0.807)` |
| `protected_subspace` | `8.55e-05 (+1.000)` | `7.01e-04 (+0.999)` |
| **`selective_forgetting`** | **`4.75e-05 (+1.000)`** | **`3.25e-04 (+1.000)`** |

Adding a learned working-memory decay gate while protecting the persistent memory subspace (`selective_forgetting`) reduces distractor MSE by **`45,000×`** (`σ = 0.05`) and **`40,000×`** (`σ = 0.15`) relative to unrestricted additive injection.

---

## Q4. Diagnostic Decoder Sample-Size Scaling (`N_train ∈ {256..16,384}`)

Clean rollouts of `16,640` trajectories (`N_test = 256`) on CUDA, comparing linear ridge vs 2-layer MLP (`128 → 64`):

| Horizon `L` | `N = 256` Ridge cos | `N = 256` MLP cos | `N = 16,384` Ridge cos | `N = 16,384` MLP cos | Exact Gate Replay MSE (Q1) |
|---:|---:|---:|---:|---:|---:|
| `1,024` | `+0.968` | `+0.980` | `+0.968` | **`+0.992`** | `1.21e-27` |
| **`4,096`** | `+0.611` | `+0.607` | `+0.641` | **`+0.912`** | `1.42e-26` |
| `16,384` | `-0.025` | `-0.036` | `+0.038` | `+0.043` | `1.88e-25` |
| `65,536` | `+0.034` | `-0.086` | `-0.045` | `-0.010` | **`3.02e-24`** |

**Key distinction established:**
- At **`L = 4,096`**, Round 4's drop (`cos = 0.61`) was primarily **sample starvation + nonlinearity**: scaling `N_train` from `256 → 16,384` lifts the MLP from **`+0.607` to `+0.912`** while ridge stays flat (`+0.611 → +0.641`).
- At **`L = 16,384–65,536`**, both linear ridge and a 2-layer MLP remain at `cos ≈ 0` even with `16,384` samples — *despite* Q1 proving exact invertibility at **`MSE = 3.02e-24`**. Thus the information is **bijectively preserved** but **nonlinearly scrambled** beyond what low-capacity global feedforward decoders can invert directly.

---

## Q5. Multi-Item Associative Key-Value Recall (`K = 4` Pairs + Distractors)

Trained at delay `d = 16` (`dk = 8, dv = 4`, distractor std `0.2`), evaluated in-distribution (`d = 16`) and out-of-distribution (`d = 48, 96`):

| Model | Params | `d = 16` MSE (cos) | `d = 48` MSE (cos) | `d = 96` MSE (cos) |
|---|---:|---|---|---|
| **`attention_kv`** *(exact ref)* | `145` | **`3.44e-03 (+0.999)`** | **`1.60e-03 (+1.000)`** | **`2.03e-05 (+1.000)`** |
| **`adaptive_clutch_kv`** | `237` | **`2.86e-01 (+0.841)`** | **`2.64e-01 (+0.844)`** | **`2.71e-01 (+0.826)`** |
| `orthogonal_rnn` | `1,536` | `7.58e-01 (+0.440)` | `1.18e+00 (-0.087)` | `1.06e+00 (+0.008)` |
| `gru` | `4,544` | `1.04e+00 (+0.062)` | `9.76e-01 (-0.077)` | `8.97e-01 (-0.025)` |

- Pairing a protected associative fast-weight subspace with a write-gated Cayley working state (`adaptive_clutch_kv`, `237` params) **generalizes flatly to `6×` the trained delay** (`d = 96: cos = +0.826`), outperforming `orthogonal_rnn` (`1,536` params, `cos = +0.008`) and `gru` (`4,544` params, `cos = -0.025`).
- Exact scaled dot-product attention (`145` params) remains the upper bound (`cos = +1.000`).
