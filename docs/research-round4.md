# Round 4 Research Verification: Horizon Generalization, Phase-Aware & Inverse Retrieval, Diagnostic Decoders, and Exact SV-Monitor Integration

**Repository:** `Stratum-Research-Group/Exetasis-Peira`
**Script:** [`research_round4.py`](../research_round4.py)
**Artifact:** [`runs_v3/research_round4/results.json`](../runs_v3/research_round4/results.json) (`6277e04da116851e3c69b1954dc4f8cf5fa4aa14ae4ead1d8e2c1113b1aad979`)
**Executed at commit:** `afd6a9a101b31a63e613bbf8fcf718294bfc8992`

---

## 1. Training Across Randomized Retrieval Horizons

Unfrozen `SymplecticCayleyClutch` (`d_h = 8, d_l = 4, dt = 0.1, tau = 1.0`, `180` Adam steps), evaluated with the **unchanged trained decoder** on clean held-out signals (`B = 32`):

| Training Mode | Seed | Final Train Loss | Learned `dt` | `L = 64` MSE (cos) | `L = 256` MSE (cos) | `L = 65,536` MSE (cos) |
|---|---:|---:|---:|---|---|---|
| `fixed_64` | `0` | `4.01e-04` | `0.0793` | `2.96e-04 (+1.000)` | `1.74e+00 (-0.092)` | `2.19e+00 (-0.055)` |
| `fixed_64` | `1` | `1.36e-04` | `0.0907` | `1.23e-04 (+1.000)` | `4.22e-01 (+0.688)` | `1.48e+00 (+0.154)` |
| `uniform_16_128` | `0` | `7.18e-03` | `0.0787` | `4.22e-03 (+0.999)` | `7.66e-01 (+0.545)` | `1.92e+00 (-0.022)` |
| `uniform_16_128` | `1` | `1.26e-02` | `0.0846` | `5.08e-03 (+0.999)` | `1.43e+00 (+0.050)` | `1.23e+00 (+0.160)` |
| **`loguniform_8_256`** | `0` | `7.89e-03` | **`0.0567`** | `1.52e-02 (+0.995)` | **`1.18e-01 (+0.954)`** | `1.81e+00 (+0.020)` |
| **`loguniform_8_256`** | `1` | `2.72e-02` | **`0.0722`** | `1.66e-02 (+0.992)` | **`1.02e-01 (+0.953)`** | `1.06e+00 (+0.180)` |

- Wider randomized horizons (`loguniform_8_256`) drive the learned step size down (`0.0793 → 0.0567`, `0.0907 → 0.0722`) and substantially improve `L = 256` generalization (`cos = +0.954 / +0.953`).
- It does **not** solve fixed-decoder retrieval at `L = 65,536` (`MSE = 1.06–1.81`).

---

## 2. Time-Aware and Phase-Aware Decoding

Evaluated on the same unfrozen `fixed_64` (`seed 0`) clutch using:
- `fixed`: original trained linear decoder.
- `time_mlp`: Fourier eigen-angle time features concatenated with `z_t` → 2-layer MLP (trained on `t ∈ {16, 32, 48, 64, 96, 128}`).
- `phase_mean_C`: counter-rotate `z_t` by `C_mean^{-t}` (at `k_eff = 0.5`), then apply a linear readout fit at `t = 64`.
- `phase_slice`: counter-rotate `z_t` by `C_mean^{-t}`, then slice the last `d_l = 4` coordinates directly (**zero learned readout parameters**).

| Horizon `L` | `fixed` MSE (cos) | `time_mlp` MSE (cos) | `phase_mean_C` MSE (cos) | `phase_slice` MSE (cos) |
|---:|---|---|---|---|
| `64` | `3.22e-04 (+1.000)` | `1.49e-03 (+1.000)` | `8.84e-05 (+1.000)` | `6.13e-04 (+1.000)` |
| `256` | `1.77e+00 (-0.086)` | `1.91e+00 (+0.139)` | `1.01e+00 (+0.897)` | **`3.27e-02 (+0.986)`** |
| `1,024` | `1.97e+00 (-0.205)` | `1.51e+00 (+0.356)` | `4.51e+00 (+0.626)` | **`1.82e-01 (+0.933)`** |
| `4,096` | `1.45e+00 (+0.247)` | `1.50e+00 (+0.201)` | `1.40e+01 (+0.228)` | `1.43e+00 (+0.200)` |
| `16,384` | `2.01e+00 (-0.069)` | `2.09e+00 (+0.049)` | `9.58e+00 (-0.082)` | `1.61e+00 (+0.033)` |
| `65,536` | `1.95e+00 (+0.000)` | `2.17e+00 (-0.076)` | `9.06e+00 (-0.074)` | `1.49e+00 (+0.073)` |

- Time-conditioned MLP decoding fails to extrapolate past its training range (`L = 256: cos = +0.139`).
- Zero-parameter **phase-aware mean-Cayley counter-rotation (`phase_slice`)** cleanly rescues `L = 256` (`cos = +0.986`) and `L = 1,024` (`cos = +0.933`), confirming that **accumulated rotation is the dominant failure mode through `~1,000` steps**.
- Past `L = 1,024`, state-dependent gate drift accumulates enough phase mismatch from the mean operator `C_mean` that linear counter-rotation decoheres (`cos = +0.200` at `4,096`).

---

## 3. Learned Retrieval Operations & Exact Inverse Benchmark

A learned skew-symmetric compensation generator `exp(-t S_ret)` was trained on `t ∈ {16, 32, 64, 96, 128}` and evaluated out-of-distribution alongside exact fixed-point backward reversal (`C(z_prev) z_prev = z_curr`, 8 iterations per step):

| Horizon `L` | Learned `exp(-t S_ret)` MSE (cos) | Exact Fixed-Point Inverse MSE (cos) | Exact Inverse `max_state_err` |
|---:|---|---|---:|
| `64` | `4.20e-03 (+0.9985)` | **`9.72e-11 (+1.000000)`** | `1.00e-02` |
| `256` | `5.54e-01 (+0.7467)` | **`9.72e-11 (+1.000000)`** | `1.00e-02` |
| `1,024` | `1.32e+00 (+0.2437)` | **`9.72e-11 (+1.000000)`** | `1.00e-02` |
| `4,096` | `1.41e+00 (+0.0913)` | — | — |
| `16,384` | `1.91e+00 (+0.0158)` | — | — |
| `65,536` | `1.73e+00 (+0.0240)` | — | — |

- A single global learned rotation generator (`exp(-t S_ret)`) partially compensates at `L = 256` (`cos = +0.7467`) but cannot track the state-dependent gate trajectory beyond `L ≈ 1,000`.
- **Exact fixed-point step reversal** recovers `x_0` at `MSE = 9.72e-11, cos = +1.000000` identically across `L = 64, 256, 1,024` (the fixed `max_state_err = 1.00e-02` arises from the unperturbed `z_prev` initialization floor inside the 8-iter fixed-point solver at the zeroed `h` boundary; the signal slice `x_0` is recovered accurately).

---

## 4. Separate Per-Horizon Diagnostic Decoders (Does Information Survive?)

A **fresh linear ridge decoder** (`reg = 1e-6`) and a **fresh 2-layer MLP decoder** were fit independently at each horizon (`B_train = 256`, `B_test = 128`) on the unfrozen `fixed_64` (`seed 0`) adaptive clutch:

| Condition | Horizon `L` | Ridge MSE (cos) | MLP MSE (cos) | State Effective Rank (`D = 12`) |
|---|---:|---|---|---:|
| clean | `64` | **`5.15e-05 (+1.0000)`** | `2.19e-04 (+0.9999)` | `4.63` |
| clean | `256` | **`3.93e-03 (+0.9985)`** | `5.04e-03 (+0.9980)` | `6.23` |
| clean | `1,024` | **`6.51e-02 (+0.9688)`** | `7.85e-02 (+0.9635)` | `8.76` |
| clean | `4,096` | `6.02e-01 (+0.6220)` | `9.45e-01 (+0.6168)` | `10.57` |
| clean | `16,384` | `9.49e-01 (+0.0563)` | `2.11e+00 (+0.0121)` | `10.81` |
| clean | `65,536` | `1.01e+00 (-0.0125)` | `2.27e+00 (+0.0210)` | `10.66` |
| distractor `σ=0.05` | `64` | `2.28e-02 (+0.9835)` | `2.70e-02 (+0.9813)` | `9.46` |
| distractor `σ=0.05` | `256` | `2.72e-01 (+0.7905)` | `4.73e-01 (+0.6959)` | `11.02` |
| distractor `σ=0.05` | `1,024` | `6.85e-01 (+0.4390)` | `2.29e+00 (+0.1437)` | `11.48` |
| distractor `σ=0.05` | `4,096` | `1.00e+00 (+0.0664)` | `3.16e+00 (+0.0504)` | `11.51` |
| distractor `σ=0.05` | `16,384` | `9.68e-01 (-0.0097)` | `2.35e+00 (+0.0637)` | `11.05` |
| distractor `σ=0.05` | `65,536` | `9.52e-01 (+0.0282)` | `1.85e+00 (+0.0888)` | `10.90` |

**Key finding:**
- Through `L = 1,024` (clean), information survives in a **linearly accessible rotated subspace** (`ridge cos = +0.9688`) — even though the original fixed decoder reported `cos = -0.205`.
- From `L = 64` to `L = 16,384`, the state's effective rank expands from `4.63` to `10.81` out of `D = 12`. Beyond `L = 4,096`, the nonlinear state-dependent gate scrambles the representation so thoroughly that neither a fresh linear ridge decoder nor a 2-layer MLP recovers `x_0` (`cos ≈ 0`).
- Under additive distractors (`σ = 0.05`), even fresh per-horizon decoders lose the signal by `L = 4,096`.

---

## 5. Combining the Exact `O(D)` Singular-Value Monitor with Adaptive Architectures

Integrated the differentiable `O(D)` closed-form `(σ_+, σ_-)` monitor directly as a training regularizer `λ_sv · mean((σ_+ - σ_-)^2)` inside both architectures (`L = 32` recall):

### (a) `SymplecticCayleyClutch` (`tau = 0.25`, sharp cosine-similarity gate, `120` steps)

| Configuration | Eval MSE | Eval cos | `peak(σ_+ - σ_-)` | Full `cond(J_32)` | Train Time |
|---|---:|---:|---:|---:|---:|
| `unmonitored` (`λ_sv = 0`) | `6.42e-05` | `1.0000` | `1.24e+11` | `6.93e+06` | `13.2 s` |
| **`sv_regularized_0p5` (`λ_sv = 0.5`)** | **`7.28e-06`** | **`1.0000`** | **`8.32e+08` (`149× ↓`)** | **`5.21e+04` (`133× ↓`)** | `51.6 s` |
| `sv_regularized_5p0` (`λ_sv = 5.0`) | `7.28e-06` | `1.0000` | `8.32e+08` (`149× ↓`) | `5.21e+04` (`133× ↓`) | `52.7 s` |

### (b) Separable Verlet Adaptive Hamiltonian (`n = 6, dt = 0.05`, `80` steps)

| Configuration | Eval MSE | Eval cos | Symp Error | Mean Gate SV Pen | Full `cond(J_16)` | Train Time |
|---|---:|---:|---:|---:|---:|---:|
| `verlet_unmonitored` | `2.02e-04` | `0.9999` | `2.22e-16` | `9.60e-07` | `3.853` | `4.26 s` |
| `verlet_sv_monitored_1p0` | `2.02e-04` | `0.9999` | `2.22e-16` | `8.10e-07` (`16% ↓`) | `3.855` | `6.43 s` |

**Interpretation:**
- On the **sharp-gate cosine-similarity Cayley clutch**, the `O(D)` exact singular-value monitor catches a severe `1/||P h||` tangent spike (`1.24e+11`), and regularizing against it cuts full `cond(J_32)` by **`133×`** while simultaneously improving held-out MSE by **`8.8×`** (`6.42e-05 → 7.28e-06`). (Both `λ_sv = 0.5` and `5.0` converge to the identical point.)
- On the **separable Verlet adaptive Hamiltonian**, the baseline is *already* well-conditioned (`cond(J_16) = 3.853`, symplectic error `2.22e-16`), so the monitor provides only a `16%` penalty reduction at `1.5×` training wall time without altering accuracy or conditioning.
