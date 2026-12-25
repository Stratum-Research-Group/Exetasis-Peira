# Round 7 Research Verification: Lyapunov Horizon of Autonomous Inversion, Smooth Rectangular SV Regularizer, Unlabeled Relevance Inference, Adaptive Delta-Rule Load Scaling, and State-Dependent Geometric Memory

**Repository:** `Stratum-Research-Group/Exetasis-Peira`
**Script:** [`research_round7.py`](../research_round7.py)
**Artifact:** [`runs_v3/research_round7/results.json`](../runs_v3/research_round7/results.json) (`30250d4335a6f15056665c94e5a4edcfafe72da428715ad23f375af975a1eba2`)
**Executed at commit:** `bbb6ec12c1756086aa9d2c13a4127aaccdaa4076`

---

## Q1. What Determines the Autonomous Inversion Horizon? (FTLE Spectrum, 2 Models)

Periodic-QR finite-time Lyapunov exponents (`qr_every = 16`), forward `1e-12` perturbation separation, and autonomous `fp_16` inversion error across intermediate horizons (`0` stored gate history, `0` checkpoints):

| `T` | `m0` `inv_MSE` (cos) | `m0` FTLE `[min, max]` | `m0` `fwd_sep` | `m1` `inv_MSE` (cos) | `m1` FTLE `[min, max]` | `m1` `fwd_sep` |
|---:|---|---|---:|---|---|---:|
| `16,384` | `1.24e-20 (+1.000)` | `[-4.78e-04, +1.03e-03]` | `2.71e-10` | `2.68e-19 (+1.000)` | `[-5.50e-04, +9.32e-04]` | `9.51e-11` |
| `20,480` | `2.18e-18 (+1.000)` | `[-4.90e-04, +9.00e-04]` | `4.83e-10` | `7.54e-17 (+1.000)` | `[-5.53e-04, +7.84e-04]` | `2.52e-10` |
| `24,576` | `2.66e-17 (+1.000)` | `[-5.18e-04, +7.96e-04]` | `1.67e-09` | `6.85e-16 (+1.000)` | `[-5.02e-04, +7.29e-04]` | `2.12e-09` |
| `32,768` | `3.72e-14 (+1.000)` | `[-4.77e-04, +6.65e-04]` | `1.71e-08` | `1.97e-12 (+1.000)` | `[-4.78e-04, +5.35e-04]` | `2.96e-09` |
| `40,960` | `3.19e-11 (+1.000)` | `[-4.90e-04, +6.22e-04]` | `7.64e-07` | `7.94e-08 (+1.000)` | `[-4.42e-04, +4.75e-04]` | `2.23e-08` |
| `49,152` | `3.59e-09 (+1.000)` | `[-4.84e-04, +6.02e-04]` | `4.68e-05` | `3.82e-06 (+1.000)` | `[-4.52e-04, +4.32e-04]` | `1.42e-07` |
| `57,344` | `1.30e-05 (+1.000)` | `[-4.72e-04, +5.94e-04]` | `4.22e-03` | `1.23e-01 (+0.961)` | `[-4.49e-04, +4.13e-04]` | `1.22e-06` |
| `65,536` | **`3.82e-01 (+0.836)`** | `[-5.26e-04, +5.45e-04]` | **`2.15e-02`** | **`6.84e-01 (+0.671)`** | `[-4.34e-04, +3.96e-04]` | **`1.49e-05`** |

**Conclusion:** Both independently trained models exhibit **smooth, monotone exponential amplification** matching a **positive Lyapunov exponent** ($\lambda_{\max} \approx +4.0\text{–}5.5 \times 10^{-4}$/step, $\lambda_{\min} \approx -4.3\text{–}5.3 \times 10^{-4}$/step) on the norm-preserving adaptive gate manifold. Even though every step preserves $\|z\|_2$ identically, the tangent flow is non-volume-preserving and chaotic, amplifying `float64` roundoff past $O(1)$ right between `T = 49,152` and `T = 65,536`.

---

## Q2. Smooth Differentiable Rectangular SV Regularizer ($\mathcal{L}_{\mathrm{SV}} = S - 2\sqrt{P}$)

Eliminates the repeated-singular-value $\sqrt{S^2 - 4P}$ discriminant completely:
$$\mathcal{L}_{\mathrm{SV}} = S - 2\sqrt{\max(P, 10^{-30})}.$$

- **Diagnostic gradient check (seeds `0, 1, 2`, CPU & CUDA):** `0` nonfinite gradient entries across all runs in PyTorch `2.15.0+cu132` *(note: the reviewer reproduced `146` nonfinite entries with the old discriminant form in PyTorch `2.8.0` CPU; the smooth form removes the $\sqrt{0}$ singularity analytically on all versions)*.
- **Finite-difference verification:** `torch.autograd.gradcheck(rectangular_sv_penalty_smooth, eps=1e-6, atol=1e-8) == True`.
- **5-seed training comparison (`seeds 0..4`, `L = 32` train, `L = 64` eval):**

| Configuration | Nonfinite Steps (5 seeds) | Median `L = 32` MSE | Median `L = 64` MSE (cos) |
|---|---:|---:|---|
| `unmonitored` | `0` | `7.54e-05` | `1.62e+00 (-0.345)` |
| `smooth_rect_0p5` | `0` | `5.89e-05` (`1.28× ↓`) | `1.66e+00 (-0.342)` |
| **`smooth_rect_5p0`** | `0` | **`2.88e-05` (`2.62× ↓`)** | `1.63e+00 (-0.081)` |

Smooth rectangular SV regularization consistently improves in-distribution `L = 32` recall across 5 seeds; it does not eliminate rotational decoherence at `L = 64`.

---

## Q3. Autonomous Memory Relevance Inference (Unified Stream, No Action Labels)

All explicit `STORE / UPDATE / FORGET` labels removed (`L = 20`, unified token stream):

| Architecture | `relevant_noise` MSE (cos) | `contradiction` MSE (cos) |
|---|---|---|
| `unrestricted_cayley_rnn` | `6.22e-01 (+0.578)` | `7.00e-01 (+0.436)` |
| **`gated_memory_cell`** | **`2.05e-01 (+0.906)`** | **`1.51e-01 (+0.905)`** |
| **`attention_unified`** *(ref)* | **`1.75e-03 (+1.000)`** | **`1.77e-03 (+0.999)`** |

Content-based admission and contradiction-overwrite policies are learned without explicit action tokens (`3.0×` lower MSE on `relevant_noise` and `4.6×` on `contradiction` vs `unrestricted_cayley_rnn`).

---

## Q4. Adaptive Delta-Rule Memory Across Load Ratio $\rho = K / d$ (`d_k = 16`, `B = 512`)

| $\rho = K/d$ | `K` | Optimal Outer | Fixed Delta ($\eta = 1$) | Tuned Delta ($\eta^*$) | RLS / Ridge ($\gamma=10^{-2}$) | Attention ($\beta = 20$) |
|---:|---:|---:|---:|---|---:|---:|
| `0.25` | `4` | `0.153` | `0.111` | **`0.111` ($\eta^* = 1.00$)** | **`0.000`** | `0.000` |
| `0.50` | `8` | `0.300` | `0.263` | **`0.239` ($\eta^* = 0.85$)** | **`0.001`** | `0.000` |
| `1.00` | `16` | `0.495` | `0.581` | **`0.461` ($\eta^* = 0.70$)** | **`0.061`** | `0.000` |
| `2.00` | `32` | `0.668` | `1.078` | `0.684` ($\eta^* = 0.50$) | **`0.498`** | `0.000` |
| `4.00` | `64` | `0.803` | `1.494` | `0.825` ($\eta^* = 0.20$) | **`0.752`** | `0.000` |
| `8.00` | `128` | `0.867` | `1.747` | `0.885` ($\eta^* = 0.20$) | **`0.858`** | `0.000` |

- The optimal delta-rule write strength $\eta^*(\rho)$ decreases monotonically from **`1.00`** ($\rho = 0.25$) to **`0.20`** ($\rho = 4.0, 8.0$), cutting the overloaded `ρ = 8.0` error in half (`1.747 → 0.885`).
- Exact ridge / RLS dominates all fixed-size linear associative updates at every load ratio (`0.000 → 0.858`).

---

## Q5. Genuinely State-Dependent Geometric Memory vs Non-Geometric Control (Unified Stream)

Every architecture processes the **exact same undifferentiated stream** of `K = 4` KV pairs + `delay` distractors (`σ = 0.2`), including `attention_unified`:

| Architecture | Params | `d = 16` MSE (cos) | `d = 48` MSE (cos) | `d = 96` MSE (cos) |
|---|---:|---|---|---|
| `non_geo_delta` | `173` | `0.274 (+0.824)` | `0.403 (+0.753)` | `0.619 (+0.638)` |
| `state_dep_cayley_delta` | `381` | `0.274 (+0.822)` | `0.409 (+0.751)` | `0.667 (+0.572)` |
| `non_geo_residual_ctrl` | `381` | **`0.271 (+0.824)`** | **`0.392 (+0.757)`** | **`0.581 (+0.636)`** |
| **`attention_unified`** *(ref)* | `145` | **`0.000 (+1.000)`** | **`0.000 (+1.000)`** | **`0.000 (+1.000)`** |

**Decisive negative result:** Even when $\Omega_t = f_\theta(M_t k_t, x_t)$ is genuinely state-dependent and evolves the persistent memory matrix $M_t \leftarrow M_t C_t^T$ directly, it provides **no accuracy or delay-transfer advantage** over its matched `381`-parameter non-geometric residual control (`0.667` vs `0.581` at `d = 96`) or the simpler `173`-parameter gated delta rule (`0.619`).
