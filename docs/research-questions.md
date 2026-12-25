# Five Research Questions: Analytical Derivation, Stiff Split, Adaptive Geometry, Benchmarks, and Applications

**Repository:** `Stratum-Research-Group/Exetasis-Peira`
**Script:** [`research_answers.py`](../research_answers.py) (`dab9b10ab5110e450f3c16f67ed416c0056dc141f7ae71e8e831205ed245b73f`)
**Artifact:** [`runs_v3/research_answers/results.json`](../runs_v3/research_answers/results.json) (`13e67be068abdf3b2844b8128c2be256d7c23d4b0c3a82a341ef8296f17b4e70`)
**Executed at commit:** `46a04456cee60632421d0650d5b8d0976172cab4` (committed at `8c1734befc0cee68a676862c7d4447e35c0e5b3e`)

---

## 1. Analytical Derivation of `C ≈ 0.180`

In `harness.py:563-601`, the linear part (`λ = 0`) of `kick-clutch-kick` splits $H = \frac{1}{2}p^T p + \frac{1}{2}q^T K q$ into explicit half-kicks for $H_A = \frac{1}{2}q^T(K - I)q$ and a middle Cayley step $\mathrm{Cay}(h J)$ for $H_B = \frac{1}{2}(p^T p + q^T q)$. Because $K - I$ and $I$ commute, diagonalizing $K = Q \Lambda Q^T$ decouples the system into $n$ independent 1D harmonic oscillators with eigenvalues $\kappa_j$.

For each mode $j$, the 1-step matrix is:
$$M_j = M_{K,j} M_C M_{K,j} = \begin{pmatrix} a_j & b_j \\ c_j & a_j \end{pmatrix}, \qquad \det M_j = 1, \qquad c_j = \frac{h}{1 + h^2/4}.$$

Every such $2\times 2$ symplectic matrix conserves the exact modified energy $\tilde{H}_j \propto p_j^2 + \tilde{\kappa}_j q_j^2$ with effective stiffness:
$$\tilde{\kappa}_j = \frac{-b_j}{c_j} = \kappa_j (1 - \delta_j), \qquad \delta_j = \frac{h^2(\kappa_j - 1)}{4}.$$

Consequences:
- **Stability limit:** $\tilde{\kappa}_j = 0 \iff h\sqrt{\kappa_j - 1} = 2$.
- **Exact single-mode oscillation amplitude:**
  $$\max_t \frac{|H_j(t) - E_{0,j}|}{E_{0,j}} = \max\!\left(\delta_j \frac{E_{\mathrm{pot},j}}{E_{0,j}},\ \frac{\delta_j}{1 - \delta_j} \frac{E_{\mathrm{kin},j}}{E_{0,j}}\right).$$
- **Multi-mode coefficient $C = \max_t \frac{|\Delta H|}{E_0} \cdot (h\sqrt{\kappa_{\max}})^{-2}$:**
  $$C \approx \frac{1}{4}\sum_{j=1}^n \frac{\kappa_j - 1}{\kappa_{\max}} \cdot \frac{E_{\mathrm{pot},j}}{E_0} \qquad (\text{for } E_{\mathrm{pot},j} \gg E_{\mathrm{kin},j}).$$

### Why `C ≈ 0.180` in the Repo Benchmark
For `build_K_stiff_gap(6, 1000, 1e-6)`, the eigenvalues are `[1.0, 3.98, 15.85, 15.85, 251.19, 1000.0]`. Under isotropic Gaussian initial conditions $z_0 \sim \mathcal{N}(0, I)$, the **ratio of expectations** must be distinguished from the **expectation (and median) of the ratio**:

- **Ratio of expectations** (a heuristic only, not $\mathbb{E}[E_{\max}/E_{\mathrm{tot}}]$):
  $$\frac{\mathbb{E}[E_{\max}]}{\mathbb{E}[E_{\mathrm{tot}}]} = \frac{1000 + 1}{\sum_j (\kappa_j + 1)} = 0.7736 \qquad (0.25 \times 0.7736 = 0.1934).$$
- **Expectation of the ratio** (200,000 Monte Carlo draws):
  $$\mathbb{E}\!\left[\frac{E_{\max}}{E_{\mathrm{tot}}}\right] = 0.6112 \qquad (0.25 \times 0.6112 = 0.1528),$$
  matching the exact single-mode mean `C_stiff = 0.1520` (`C_coh = 0.1703`).
- **Median of the ratio** (200,000 Monte Carlo draws — the statistic measured in `A5_t_exponent`):
  $$\operatorname{median}\!\left(\frac{E_{\max}}{E_{\mathrm{tot}}}\right) = 0.7142 \qquad (0.25 \times 0.7142 = 0.1786),$$
  matching the exact single-mode median `C_stiff = 0.1778` (`C_coh = 0.1908`) and the repo's measured `C = 0.1801 ± 0.0089`. The left tail of small-$q_{\max}$ draws pulls the **mean** below the **median**.

### Quantitative Verification
- **Pure stiff-mode check** ($q_0 = Q_{:,-1}, p_0 = 0$): simulated `0.249746` vs exact formula $0.25 \cdot \frac{999}{1000} = 0.249750$.
- **Correlation across 100 seeds:** `r(sim, theory_coherent) = 0.999977`.
- **500-seed theoretical median `C`:** `stiff_only = 0.1697`, `coherent = 0.1845`, `leading = 0.1847` (matching `A5_t_exponent`: `0.1801 ± 0.0089`).

### Dependence on Initial Conditions (100 seeds)
`C` is **not** a universal scheme constant — it tracks the energy distribution:

| Initial Condition Distribution | Median `C` | Mean `C` | Std `C` |
|---|---:|---:|---:|
| `isotropic_N0I (repo)` | `0.1945` | `0.1690` | `0.0671` |
| `equipartition_energy_modes` | `0.0337` | `0.0390` | `0.0261` |
| `kinetic_only_z_p` | `0.0490` | `0.0582` | `0.0445` |
| `stiff_mode_only` | `0.2497` | `0.2497` | `2.78e-17` |
| `soft_mode_only` | `4.99e-13` | `4.99e-13` | `2.02e-28` |

The large `std = 0.0671` under isotropic Gaussian initial conditions comes from the heavy $\chi^2_1$ ratio variance and explains the 30-seed scatter observed across `ens1` (`0.1507`) vs `ens2` (`0.1858`).

### Dependence on Stiffness Spectrum (100 seeds)

| Spectrum | Sim Median `C` | Theory Coherent Median `C` |
|---|---:|---:|
| `geom_1_to_1e3_gap (repo)` | `0.1711` | `0.1713` |
| `all_modes_at_1e3` | `0.2492` | `0.2495` |
| `one_stiff_1e3_rest_1` | `0.2395` | `0.2395` |
| `linear_1_to_1e3` | `0.1703` | `0.1742` |

---

## 2. Full Stiff-Generator Cayley Split (`Ω_K` Inside Cayley)

Moving the full stiff linear generator $\Omega_K = \begin{pmatrix} 0 & -K \\ I & 0 \end{pmatrix}$ inside $\mathrm{Cay}(h \Omega_K)$ and leaving only the nonlinear term $\lambda q^3$ in the explicit half-kicks removes the $h\sqrt{\kappa} < 2$ stability wall completely (`κ = 1e5, gap = 1e-6, T = 10.0`):

| `dt·√κ` | `cond_lhs` | `Ω_K`-split (`λ=0`) | `Ω_K`-split (`λ=1`) | `I`-split (`λ=1`) | Verlet (`λ=1`) |
|---:|---:|---:|---:|---:|---:|
| `0.50` | `5.88e+03` | `2.09e-13` | `5.89e-07` | `5.27e-02` | `5.27e-02` |
| `1.50` | `3.60e+04` | `2.82e-13` | `5.15e-06` | `4.74e-01` | `4.74e-01` |
| `2.00` | `5.00e+04` | `1.38e-13` | `8.62e-06` | `inf` | `inf` |
| `3.16` | `7.14e+04` | `1.81e-14` | `2.24e-05` | `inf` | `inf` |
| `10.00` | `9.62e+04` | `4.45e-13` | `3.52e-04` | `inf` | `inf` |
| `50.00` | `9.98e+04` | `1.33e-12` | `4.61e-03` | `inf` | `inf` |
| `100.00` | `1.00e+05` | `4.69e-13` | `1.09e-02` | `inf` | `inf` |

- **Linear flow (`λ = 0`):** Unconditionally A-stable and energy-preserving to `1e-14–1e-12` at every `dt·√κ` tested (including `100.0`).
- **Nonlinear stiff flow (`λ = 1`):** Remains accurate (`1.09e-02` at `dt·√κ = 100.0`, `2.24e-05` at `3.16`) far beyond the explicit stability limit where both `I`-split and Verlet diverge (`inf`).
- **Tradeoff:** High-frequency phase velocity is compressed via $\tilde{\omega} = \frac{2}{h}\arctan(h\omega/2)$ (at `dsk = 0.5`, `omega_ratio = 0.980`; at larger `dsk`, fast modes alias downward toward $\pi/h$).

---

## 3. Geometric Properties of the Adaptive Clutch (`per_token_gate=True`)

In `clutch/symplectic_clutch.py:258-281`, $\Phi(z) = \mathrm{Cay}(h \Omega(z)) z$ uses a state-dependent gate $k(z) = \sigma\!\left(\frac{\cos(P h_h, h_l) - \gamma}{\tau}\right)$.

Differentiating $(I - \frac{h}{2}\Omega(z))\Phi(z) = (I + \frac{h}{2}\Omega(z))z$ yields the **exact full nonlinear Jacobian**:
$$D\Phi(z) = C(z) + u(z)\, (\nabla_z k(z))^T, \qquad u(z) = \frac{h}{2}\left(I - \frac{h}{2}\Omega(z)\right)^{-1} \Omega'\, (z + \Phi(z)).$$

Verified numerically via PyTorch autograd (`d_high=8, d_low=4, dt=0.1, tau=0.25`):

| Property | Adaptive (`per_token_gate=True`) | Frozen-$k$ control ($\nabla_z k = 0$) | Verdict |
|---|---:|---:|---|
| Norm preservation $\max |\Delta \|z\||/\|z\|$ | `4.22e-16` | — | **TRUE** |
| Rank-1 structure ($\sigma_2 / \sigma_1$ of $D\Phi - C$) | `8.41e-14` | — | **TRUE** |
| Jacobian orthogonality $\|D\Phi^T D\Phi - I\|_\infty$ | `2.36e-02` | `7.77e-16` | **FALSE** |
| Jacobian symplecticity $\|D\Phi^T J D\Phi - J\|_\infty$ | `2.33e-02` | — | **FALSE** |
| Volume preservation $|\det D\Phi - 1|$ | `9.83e-03` | `4.44e-16` | **FALSE** |
| Time-reversibility $\|\Phi_{-h}(\Phi_h(z)) - z\|_\infty$ | `3.97e-04` | `6.66e-16` | **FALSE** |

**Summary:** The adaptive per-token clutch is **norm-preserving**, **not** symplectic, volume-preserving, or time-reversible.

---

## 4. Equal-Cost / Equal-Accuracy Benchmark (`n = 6, κ = 1e3, λ = 1.0, T = 10.0`)

| Method | `dt` (`dsk`) | Wall (ms) | `max_rel_E` | Endpoint error vs `Yoshida4(dt=1e-4)` |
|---|---:|---:|---:|---:|
| `verlet` | `0.005` (`0.16`) | `41.35` | `5.09e-03` | `3.52e+00` |
| `verlet` | `0.050` (`1.58`) | `3.91` | `5.07e-01` | `5.93e+00` |
| `I_split` (current clutch) | `0.005` (`0.16`) | `39.61` | `5.08e-03` | `3.51e+00` |
| `I_split` (current clutch) | `0.050` (`1.58`) | `6.80` | `5.06e-01` | `7.01e+00` |
| `omega_K_split` | `0.005` (`0.16`) | `54.21` | `2.58e-05` | `3.59e+00` |
| `omega_K_split` | `0.050` (`1.58`) | `5.81` | `2.76e-03` | `1.94e+01` |
| `implicit_midpoint` | `0.005` (`0.16`) | `264.74` | `1.04e-05` | `3.59e+00` |
| `implicit_midpoint` | `0.050` (`1.58`) | `31.47` | `8.48e-04` | `1.86e+01` |
| `yoshida4` | `0.005` (`0.16`) | `107.92` | `3.84e-05` | `1.19e-01` |
| `yoshida4` | `0.050` (`1.58`) | `0.37` | `inf` | `inf` |
| `exponential_split` | `0.005` (`0.16`) | `36.74` | `2.40e-05` | **`6.56e-05`** |
| `exponential_split` | `0.050` (`1.58`) | `5.21` | `3.38e-03` | **`1.17e-02`** |

**Takeaway:**
- `I_split` matches Verlet's energy error and adds overhead at large `dt`.
- `omega_K_split` beats `implicit_midpoint` by **`~5×` wall time** at comparable energy error (`2.58e-05` vs `1.04e-05` at `dt = 0.005`) and stays stable where `yoshida4` blows up.
- **`exponential_split` (`exp(h Ω_K)`) dominates on endpoint/phase accuracy** at equal wall time (`6.56e-05` vs `3.59` for `omega_K_split` at `dt = 0.005`), because it has zero linear frequency distortion. The Cayley kernel's niche is avoiding eigendecomposition/matrix exponentials (e.g., defective or rapidly changing operators).

---

## 5. External Application Results

### 5a. Deep-Sequence Gradient Conditioning (`d_high=8, d_low=4`, `L = 64, 128, 256`)

| Depth `L` | `SymplecticCayleyClutch` (`per_token_gate=True`) | `DissipativeClutch` | `tanh`-RNN |
|---:|---|---|---|
| `64` | `norm = 1.0000`, `grad = 6.713e+00` | `norm = 4.08e-01`, `grad = 2.73e+00` | `norm = 5.80e-01`, `grad = 3.60e-01` |
| `128` | `norm = 1.0000`, `grad = 6.713e+00` | `norm = 4.01e-01`, `grad = 2.63e+00` | `norm = 5.57e-01`, `grad = 7.92e-01` |
| `256` | `norm = 1.0000`, `grad = 6.713e+00` | `norm = 3.86e-01`, `grad = 2.44e+00` | `norm = 5.72e-01`, `grad = 6.63e-01` |

`SymplecticCayleyClutch` preserves **exact** state norm (`1.0000`) and **constant** backpropagated gradient norm (`6.713`) with zero attenuation from `L = 64` to `L = 256`, outperforming both `DissipativeClutch` and `tanh`-RNN.

### 5b. Stiff Nonlinear FPUT-Like Lattice (`n = 16, κ_max = 10001, λ = 1.0, T = 5.0`)

| `dt·√κ_max` | `Ω_K`-split Cayley | Velocity Verlet | Yoshida-4 |
|---:|---:|---:|---:|
| `1.0` | **`4.48e-07`** | `1.89e-01` | `1.12e-01` |
| `2.5` | **`6.28e-06`** | `inf` | `inf` |
| `5.0` | **`9.38e-06`** | `inf` | `inf` |
| `10.0` | **`2.25e-05`** | `inf` | `inf` |

At `dt·√κ_max = 1.0`, `Ω_K`-split is over **$2.5\times 10^5\times$ more accurate** in energy than both Verlet and Yoshida-4; at `2.5–10.0`, explicit methods diverge immediately while `Ω_K`-split stays at `6.28e-06` to `2.25e-05`.
