# Five Follow-Up Research Questions: Jacobian Control, Adaptive Hamiltonians, Pre-Warping, Time-Varying Generators, and 65,536-Step Retention

**Repository:** `Stratum-Research-Group/Exetasis-Peira`
**Script:** [`research_followups.py`](../research_followups.py)
**Artifact:** [`runs_v3/research_followups/results.json`](../runs_v3/research_followups/results.json) (`30e61375192e55b57db6eabfeffbd106ad9ea4120b7d3944d6e0052cb386f6c7`)
**Executed at commit:** `4fe4f757500234868e9fc9baceebb1be97197469`

---

## 1. Analytical Control of the Rank-1 Jacobian Correction

From the exact Jacobian $D\Phi(z) = C(z) + u(z) (\nabla_z k(z))^T = C(z)(I + w v^T)$ where $C(z) \in O(D)$ and $w = C(z)^T u(z)$:

- **Exact spectrum structure:** **$D - 2$ singular values are identically `1.0`**. Only **2** singular values move under the rank-1 update.
- **Analytical bound:** Using $\|(I - \frac{h}{2}\Omega)^{-1}\|_2 \le 1$ (for skew $\Omega$), $\|z + \Phi(z)\|_2 \le 2\|z\|_2$, $|\sigma'| \le \frac{1}{4}$, and $\|\nabla \cos(a,b)\|_2 \le \frac{1}{\|a\|_2} + \frac{1}{\|b\|_2}$:
  $$\sigma_{\max}(D\Phi) \le 1 + \beta(z), \qquad \sigma_{\min}(D\Phi) \ge 1 - \beta(z),$$
  $$\beta(z) \le \frac{h \|\Omega'\|_2}{4\tau}\left(\frac{\|z\|_2}{\|P h_h\|_2} + \frac{\|z\|_2}{\|h_l\|_2}\right).$$
  The state scale $\|z\|_2$ cancels except near zero sub-blocks ($\|P h_h\| \to 0$ or $\|h_l\| \to 0$); choosing $\tau$ (or a small denominator floor) bounds amplification and attenuation analytically.

| Regime | `sv_min` | `sv_max` | Unit SVs | Analytical Bound `1+β` | Bound Holds? | `grad_ratio @ 256` |
|---|---:|---:|---:|---:|---|---:|
| `uncontrolled (tau=0.05, dt=0.25)` | `0.9987` | `1.0011` | `10/12` | `2.8556` | `True` | `1.0000` |
| `moderate (tau=0.25, dt=0.10)` | `0.9819` | `1.0148` | `10/12` | `1.1484` | `True` | `1.0000` |
| `controlled (tau=2.0, dt=0.05)` | `0.9982` | `1.0014` | `10/12` | `1.0093` | `True` | `1.0000` |
| `tight (tau=5.0, dt=0.02)` | `0.9996` | `1.0003` | `10/12` | `1.0019` | `True` | `1.0000` |

*(At `tau=0.05` the particular draw sat in the saturated sigmoid tail where $\sigma' \approx 0$; the looser worst-case bound `2.8556` covers the transition zone $\cos \approx \gamma$.)*

---

## 2. Genuinely Symplectic Adaptive Coupling via a Learned Hamiltonian

**Yes — both separable and non-separable constructions are genuinely symplectic to machine precision:**

- **Separable learned Hamiltonian** $H_\theta(p, q) = \frac{1}{2}\|p\|^2 + \frac{1}{2}q^T K q + k_\theta(q)\cdot\frac{1}{2}q^T C q$, stepped with Velocity Verlet using the **exact** force $-\nabla_q[k_\theta(q)\frac{1}{2}q^T C q]$ (including $\nabla k_\theta$).
- **Non-separable learned Hamiltonian** $H_\theta(p, q) = \frac{1}{2}\|p\|^2 + \frac{1}{2}q^T K q + k_\theta(p, q)\cdot(p^T M q)$ (true bidirectional `p-q` adaptive coupling), stepped with differentiable implicit midpoint (18 fixed-point iterations).

| Construction | Symplectic Error $\|D\Phi^T J D\Phi - J\|_\infty$ | $|\det D\Phi - 1|$ | `max_rel_E` (500 steps) | Verdict |
|---|---:|---:|---:|---|
| Separable (`Verlet`) | `4.72e-16` | `2.22e-16` | `4.46e-02` | **Symplectic** |
| Non-separable (`Implicit Midpoint`) | `1.51e-12` | `3.57e-12` | — | **Symplectic** |

---

## 3. Preserving Energy While Correcting Cayley Frequency Distortion

For a single target frequency $\omega_*$ with $h\omega_* < \pi$, **frequency pre-warping** replaces $h$ by:
$$\hat{h} = \frac{2}{\omega_*}\tan\!\left(\frac{h\omega_*}{2}\right),$$
so $\mathrm{Cay}(\hat{h}\Omega)$ matches $\exp(h\Omega)$ on mode $\omega_*$ exactly while remaining rational, symplectic, and energy-preserving (`n=6, κ=1e3, dt=0.05, dsk=1.58, T=10.0`):

| Method | `max_rel_E` | Symplectic Error | Endpoint Error (random IC) | Endpoint Error (stiff mode) |
|---|---:|---:|---:|---:|
| `cayley_pade11` | `2.41e-15` | `2.05e-15` | `1.98e+01` | `2.49e+01` |
| `prewarped_cayley_wmax` | `1.80e-14` | `4.02e-15` | **`6.78e+00`** | **`1.47e-12`** |
| `pade22_symplectic` | `2.78e-15` | `2.47e-15` | `1.50e+01` | `2.05e+01` |

- Pre-warping cancels frequency distortion at $\omega_{\max}$ by **13 orders of magnitude** (`24.9 → 1.47e-12`) while preserving energy to `1.80e-14`.
- **Limit:** A single scalar $\hat{h}$ corrects one target frequency at a time and requires $h\omega_* < \pi$. Across a broad spectrum without diagonalization, diagonal Padé-(2,2) stays symplectic and energy-preserving (`2.78e-15`) and modestly reduces error (`24.9 → 20.5`).

---

## 4. Time-Varying Generators: `sm_120` CUDA Cayley vs `torch.linalg.matrix_exp`

With a **distinct random skew generator $\Omega_t$ at every step** (`200` steps, `float64`, RTX 5060 Ti `sm_120`):

| `D` | `B` | CUDA Cayley (ms) | `matrix_exp` (ms) | Speedup (Cayley / `expm`) | Norm err (Cayley) |
|---:|---:|---:|---:|---:|---:|
| `8` | `1` | `16.49` | `43.32` | **`2.63×`** | `1.40e-15` |
| `8` | `64` | `30.85` | `48.80` | **`1.58×`** | `7.79e-15` |
| `8` | `1024` | `26.50` | `52.21` | **`1.97×`** | `3.13e-14` |
| `12` | `1` | `21.12` | `42.32` | **`2.00×`** | `1.96e-15` |
| `12` | `64` | `18.42` | `43.56` | **`2.36×`** | `7.03e-15` |
| `12` | `1024` | `22.06` | `38.36` | **`1.74×`** | `1.48e-14` |
| `24` | `1` | `30.17` | `39.51` | **`1.31×`** | `4.00e-16` |
| `24` | `64` | `29.00` | `42.29` | **`1.46×`** | `9.23e-15` |
| `24` | `1024` | `52.91` | `41.68` | `0.79×` | `1.03e-14` |

**Yes** on **8/9** shapes (`1.31×–2.63×` faster across `D = 8, 12` and `D = 24, B ≤ 64`). Crossover to `matrix_exp` occurs at `D = 24, B = 1024` (`0.79×`).

---

## 5. 65,536-Step Retention and Trained Delayed-Recall Task

*Horizon disclosure:* BPTT training ran at **`L = 64`** (`200` Adam steps, `d_high=8, d_low=4`, continuous `d=4` signal recall). Long-horizon retention was evaluated at **`L = 65,536`** via exact matrix power $C^{65536}$ for the trained `SymplecticCayleyClutch` and via `1,024`-step rollout for `DissipativeClutch` and `tanh`-RNN. End-to-end 65,536-step BPTT training was **not** run.

| Model | Trained `L=64` MSE | `L=64` Cosine Sim | Long-Horizon Retention |
|---|---:|---:|---|
| `SymplecticCayleyClutch` | `4.91e-04` | `0.9999` | `L=65,536`: `norm_ratio = 0.99999999999935`, `cond(C^65536) = 1.0000000000105`, `sv_min = 0.9999999999944` |
| `DissipativeClutch` | `3.03e-06` | `1.0000` | `L=1,024`: **exploded** (`norm_ratio = 5.94×10⁵`) |
| `tanh`-RNN | `4.56e-01` | `0.7877` | `L=1,024`: `norm_ratio = 1.616` (saturated / lossy) |

**Honest takeaway:** At the short trained horizon `L = 64`, `DissipativeClutch` actually achieved a lower MSE (`3.03e-06` vs `4.91e-04`), but its explicit Euler update became unstable and blew up by `594,218×` at `L = 1,024`. The trained `SymplecticCayleyClutch` stays completely lossless at `L = 65,536` (`cond = 1 + 1.05e-11`, `sv_min = 1 - 5.6e-12`).

---

## 6. Correction: Gradient Preservation Under Nontrivial Losses (`nontrivial_grad_check.py`)

Because the squared-norm loss $\mathcal{L} = \|z_L\|_2^2$ has gradient identically equal to $2 z_0$ for *any* norm-preserving map, it cannot detect tangent-space distortion. [`nontrivial_grad_check.py`](../nontrivial_grad_check.py) (`runs_v3/nontrivial_grad_check/results.json`, SHA-256 `ac6077d4b3ddae89d5faede1ba387e2a1c205bd167922f53f9b59379e8af366a`) replaces it with three nontrivial diagnostics across `L ∈ {64, 128, 256}`:

1. Full $L$-step Jacobian $J_L = \partial z_L / \partial z_0$ singular value spectrum (`sv_min`, `sv_max`, `cond`).
2. Random directional probe loss $\mathcal{L} = v^T z_L$ with $v \perp z_L$ (8 unit vectors).
3. Linear readout task loss $\mathcal{L} = \mathrm{MSE}(W z_L, y_{\text{target}})$ (gradient norm ratio vs `L = 0`).

| Depth `L` | Model | `sv_min` | `sv_max` | `cond(J_L)` | Probe Grad Mean | MSE Grad Ratio |
|---:|---|---:|---:|---:|---:|---:|
| `64` | `symplectic_clutch_adaptive` (`tau=0.25, dt=0.1`) | `6.82e-01` | `1.12e+00` | `1.65e+00` | `9.84e-01` | `1.11e+00` |
| `64` | `symplectic_clutch_controlled` (`tau=2.0, dt=0.05`) | `9.09e-01` | `1.03e+00` | **`1.13e+00`** | **`9.93e-01`** | **`1.10e+00`** |
| `64` | `dissipative_clutch` | `3.19e-10` | `9.98e-01` | `3.13e+09` | `5.49e-01` | `4.12e-01` |
| `64` | `tanh_rnn` | `7.31e-20` | `3.51e-02` | `4.81e+17` | `1.03e-02` | `1.39e-03` |
| `128` | `symplectic_clutch_adaptive` | `7.46e-01` | `1.14e+00` | `1.53e+00` | `9.92e-01` | `1.04e+00` |
| `128` | `symplectic_clutch_controlled` | `9.08e-01` | `1.03e+00` | **`1.13e+00`** | **`9.94e-01`** | **`1.12e+00`** |
| `128` | `dissipative_clutch` | `2.16e-17` | `9.95e-01` | `4.61e+16` | `5.32e-01` | `3.74e-01` |
| `128` | `tanh_rnn` | `1.81e-24` | `1.07e-06` | `5.91e+17` | `3.18e-07` | `4.52e-08` |
| `256` | `symplectic_clutch_adaptive` | `3.86e-01` | `3.05e+00` | `7.90e+00` | `1.27e+00` | `6.19e-01` |
| `256` | `symplectic_clutch_controlled` | `8.93e-01` | `1.16e+00` | **`1.30e+00`** | **`1.01e+00`** | **`9.41e-01`** |
| `256` | `dissipative_clutch` | `1.04e-17` | `9.85e-01` | `9.52e+16` | `4.70e-01` | `2.19e-01` |
| `256` | `tanh_rnn` | `6.12e-34` | `2.45e-15` | `2.45e+15` | `7.30e-16` | `1.03e-16` |

- The squared-norm loss *did* mask real tangent distortion: at `L = 256`, the uncontrolled adaptive clutch (`tau=0.25, dt=0.1`) has `cond(J_256) = 7.90` (`sv ∈ [0.386, 3.047]`).
- Tightening `tau=2.0, dt=0.05` (per the §1 rank-1 bound) keeps **`cond(J_256) = 1.30`** (`sv ∈ [0.893, 1.159]`, `probe_grad = 1.010`, `mse_ratio = 0.941`).
- At the same depth, `DissipativeClutch` collapses in damped directions (`cond = 9.52e+16`) and `tanh`-RNN vanishes (`mse_ratio = 1.03e-16`).
