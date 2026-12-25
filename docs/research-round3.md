# Round 3 Research Verification: Exact Singular Values, Trainable Symplectic Hamiltonians, Broadband Phase Error, GPU Autograd Benchmarks, and Unfrozen 65,536-Step Recall

**Repository:** `Stratum-Research-Group/Exetasis-Peira`
**Script:** [`research_round3.py`](../research_round3.py)
**Artifact:** [`runs_v3/research_round3/results.json`](../runs_v3/research_round3/results.json) (`d393f2b40d76a32a58afdc9978d5d78c058acbc1f68900ac417c76e6220f04ac`)
**Executed at commit:** `1ecfdd621529098c25ce0f0d1ea1b13aa433e02e`

---

## Review Corrections Folded In
- **Projection norm $\|P\|_2$:** For unrestricted learned projections, the rank-1 Jacobian bound explicitly includes $\|P\|_2$:
  $$\beta(z) \le \frac{h \|\Omega'\|_2}{4\tau}\left(\frac{\|P\|_2 \|z\|_2}{\|P h_h\|_2} + \frac{\|z\|_2}{\|h_l\|_2}\right).$$
- **Local vs long-sequence stability:** Local single-step singular-value bounds do *not* establish long-sequence stability.
- **Lowest-mode frequency overshoot:** Confirmed directly in §3 (`prewarped_cayley_wmax` overshoots the lowest mode by **`+27.763%`**).

---

## Q1. Exact Closed-Form for the Two Exceptional Singular Values of $D\Phi = C(I + w v^T)$

Since $C \in O(D)$, the singular values of $D\Phi = C(I + w v^T)$ equal those of $I + w v^T$. On $\operatorname{span}(w, v)^\perp$ ($D - 2$ dimensions), all singular values are identically **`1`**. On the 2D subspace $\operatorname{span}(w, v)$, letting:
$$\alpha = w^T v, \qquad \beta = \|w\|_2 \|v\|_2, \qquad \operatorname{tr}_2 = 2 + 2\alpha + \beta^2,$$
the two exceptional singular values satisfy $\sigma_+^2 + \sigma_-^2 = \operatorname{tr}_2$ and $\sigma_+\sigma_- = |1 + \alpha|$, giving the **$O(D)$, fully differentiable closed form** (3 dot products, zero SVD):
$$\sigma_\pm = \frac{\sqrt{\operatorname{tr}_2 + 2|1 + \alpha|} \pm \sqrt{\operatorname{tr}_2 - 2|1 + \alpha|}}{2}.$$
*(When $1 + \alpha \ge 0$, this simplifies further to $\frac{1}{2}\left(\sqrt{(2 + \alpha)^2 + \beta^2 - \alpha^2} \pm \beta\right)$.)*

- **50 random rank-1 updates (including $1 + \alpha < 0$):** `max |err_sigma_max| = 2.66e-15`, `max |err_sigma_min| = 3.89e-16`.
- **Actual adaptive clutch with perturbed `||P||_2 = 2.50`:** closed-form `[0.981949, 1.014810]` vs full SVD `[0.981949, 1.014810]` (**error = `7.77e-16`**).

---

## Q2. Trainable Genuinely Symplectic Adaptive Hamiltonians (`L = 32` Delayed Recall)

| Model | `L=32` Eval MSE | Cosine Sim | Symplectic Error (start → end) | `cond(J_16)` | Cost (ms/step) |
|---|---:|---:|---|---:|---:|
| **Separable Verlet** (exact autograd force) | **`2.02e-04`** | **`0.9999`** | **`3.33e-16 → 2.22e-16`** | **`3.85`** | **`33.4`** |
| **Non-separable Implicit Midpoint** (12 fixed-point iters) | `2.54e-01` | `0.8920` | `8.39e-13 → 1.95e-12` | `inf` | `266.4` |

- **Separable learned Hamiltonian + Verlet** trains cleanly, maintains machine-precision symplecticity (`2.22e-16`) throughout training, keeps `cond(J_16) = 3.85`, and is `8×` faster than implicit midpoint.
- **Non-separable learned Hamiltonian + implicit midpoint** preserves symplecticity to `~1e-12` per step, but is far slower and harder to optimize stably (diverged tangent map `cond(J_16) = inf`).

---

## Q3. Broadband Frequency Correction (`ω ∈ [1.0, 31.62]`, `dt = 0.05`)

| Method | Solves / Step | Worst-Case Freq Err | Lowest Mode (`ω = 1.0`) | Highest Mode (`ω = 31.62`) |
|---|---:|---:|---:|---:|
| `cayley_pade11` | `1` | `15.382%` | `-0.021%` | `-15.382%` |
| `prewarped_cayley_wmax` | `1` | `27.763%` | **`+27.763%`** | `+0.000%` |
| `cayley_2substeps` | `2` | `4.769%` | `-0.005%` | `-4.769%` |
| `pade22_symplectic` | `2` | **`0.742%`** | `-0.000%` | `-0.742%` |
| **`pade33_symplectic`** | `3` | **`0.014%`** | **`-0.000%`** | **`-0.014%`** |
| `yoshida4_cayley` | `3` | `10.829%` | `-0.000%` | `-10.829%` |

- Scalar pre-warping fixes `ω_max` exactly but pushes the lowest mode up by **`+27.763%`**.
- **Diagonal Padé-(3,3)** (3 solves, rational, symplectic, energy-preserving) suppresses worst-case broadband error to **`0.014%`** — **`1,100×` better** than standard Cayley and **`770×` better** than Yoshida-4 Cayley at the same 3 solves.

---

## Q4. Per-Batch Distinct Generators GPU Benchmark (Fwd + Bwd, Repeated 95% CIs)

RTX 5060 Ti (`sm_120`), `B = 256` distinct skew generators per step, `float64`, `dt = 0.01`, `15` repeats:

| `D` | Cayley Fwd (ms) | `matrix_exp` Fwd (ms) | Fwd Speedup | Cayley Fwd+Bwd (ms) | `matrix_exp` Fwd+Bwd (ms) | Fwd+Bwd Speedup | `max |z_cay - z_exp|` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `8` | `0.121` | `0.356` | **`2.94×`** | `0.536` | `1.220` | **`2.28×`** | `1.02e-05` |
| `12` | `0.124` | `0.474` | **`3.81×`** | `0.722` | `2.681` | **`3.72×`** | `1.34e-05` |
| `24` | `0.236` | `0.779` | **`3.30×`** | `0.799` | `5.787` | **`7.24×`** | `3.53e-05` |
| `32` | `0.279` | `0.649` | **`2.33×`** | `0.675` | `7.668` | **`11.37×`** | `5.45e-05` |
| `64` | `0.664` | `3.503` | **`5.28×`** | **`1.394`** | `53.865` | **`38.65×`** | `2.03e-04` |

*(Full 95% CIs and std deviations are stored in `runs_v3/research_round3/results.json`.)* The backward pass of `torch.linalg.matrix_exp` scales sharply worse than `torch.linalg.solve` as `D` grows — yielding a **`38.65×` forward+backward speedup at `D = 64`**.

---

## Q5. Actual Unfrozen Adaptive Clutch at Horizons `64..65,536` (Unchanged Trained Decoder)

Trained at `L = 64` (`150` Adam steps, `d_high=8, d_low=4`, `tau=1.0, dt=0.1`), evaluated **with the gate unfrozen and the unchanged trained decoder**:

| Horizon | Adaptive (`seed 0`, clean) | Adaptive (`seed 1`, clean) | Adaptive (`distractor σ=0.05`) | Orthogonal Baseline |
|---:|---|---|---|---|
| `64` | `MSE=4.95e-04, cos=+1.000, n=1.0000` | `MSE=2.20e-04, cos=+1.000` | `MSE=6.19e-03, cos=+0.996` | `MSE=1.12e-03, cos=+1.000` |
| `256` | `MSE=1.72e+00, cos=-0.081, n=1.0000` | `MSE=4.17e-01, cos=+0.670` | `MSE=1.92e+00, cos=+0.065` | `MSE=1.24e+00, cos=+0.380` |
| `1,024` | `MSE=1.81e+00, cos=-0.116, n=1.0000` | `MSE=1.76e+00, cos=-0.323` | `MSE=3.55e+00, cos=-0.153` | `MSE=2.20e+00, cos=-0.190` |
| `4,096` | `MSE=1.28e+00, cos=+0.246, n=1.0000` | `MSE=1.22e+00, cos=+0.219` | `MSE=1.02e+01, cos=+0.068` | `MSE=1.07e+00, cos=+0.517` |
| `16,384` | `MSE=1.57e+00, cos=+0.193, n=1.0000` | `MSE=1.26e+00, cos=+0.059` | `MSE=3.98e+01, cos=-0.095` | `MSE=5.52e-01, cos=+0.762` |
| `65,536` | `MSE=2.01e+00, cos=-0.080, n=1.0000` | `MSE=1.58e+00, cos=-0.019` | **`MSE=1.22e+02, cos=+0.054`** | `MSE=6.47e-01, cos=+0.669` |

**Honest status table:**
- Norm preservation through `65,536` steps (unfrozen adaptive clutch): **YES** (`norm_ratio = 1.00000000000015`).
- Unchanged trained decoder retrieves signal beyond `L = 64`: **NO** (phase rotation scrambles readout orientation; `MSE = 1.28–2.01`).
- Retention under additive distracting inputs (`σ = 0.05`): **NO** (norm-preserving dynamics cannot forget ungated noise; `MSE` grows as a random walk to `122.3` at `65,536`).
