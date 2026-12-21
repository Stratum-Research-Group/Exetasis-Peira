# Usability Boundaries, Time-Invariance, and Eigenbasis-Free Arithmetic of a Symplectic Cayley Clutch

**Status:** Draft technical note (assembled from verified repository artifacts)
**Repository:** `Stratum-Research-Group/Exetasis-Peira`
**Verified baseline commit:** `main` @ `863eecd` (21 December 2026)
**Provenance:** Forked from `Stratum-Research-Group/imf@334d889a0d06ef8182ac00628080c94ebd721865`; the clutch implementation (`clutch/`, `csrc/`) lives in this repository and its SHA-256 hashes are tracked in [`clutch/PROVENANCE.json`](../clutch/PROVENANCE.json) (Gate `G8`).

---

## Abstract

We characterize the numerical behavior of a symplectic Cayley clutch integrator using a falsification-first harness with explicit negative controls, mutation testing, and a compiled `sm_120` `float64` CUDA kernel. Separating known integrator properties (validated rather than claimed as findings) from new empirical results, we establish three main findings:

1. **Quadratic usability law and time-invariance.** In the stiff harmonic-coupled regime (`κ = 1e3`, `gap = 1e-6`, `g = 0.05`), the median relative energy error obeys `med_E = C · (dt·√κ)²` with `C ≈ 0.180` (`0.166–0.190`, sample mean `0.1801 ± 0.0089` across five independent physical times `T ∈ [1, 100]`, 100 disjoint seeds per `T`). The `P/D` boundary at `dt·√κ = 0.52` is a `50/50` contour across two decades of physical time. A weighted log-log fit yields secular exponent `α = 0.0132 ± 0.0156` (rescaled by `√(χ²/dof) = 0.752`, 95% CI `[-0.0174, +0.0439]`, i.e., `α ≤ 0.044`), ruling out `med_E ∝ √T` (`α = 0.5`) at `23.4σ` using the unscaled bootstrap SE `0.0208` (`31.2σ` using the rescaled SE `0.0156`).
2. **Deconfounded scaling variable.** Holding `κ` fixed and sweeping `dt` at constant physical time `T = 10.0` breaks the collinearity between `cond_K` and `dt·√κ`. Both `κ = 1e3` and `κ = 1e4` flip `P → D` (`0.351 → 0.534`) and `D → F` (`1.874 → 2.848`) at identical grid steps, bounding any effect of a `10×` increase in `cond(I − dt/2·Ω_K)` below one grid step. The usability threshold `√(g / C)` is descriptive of the chosen tolerance `g`, whereas the `D → F` failure boundary reproduces the analytical Störmer-Verlet stability limit `dt·√κ ∈ [1.975, 2.000]` and is kept strictly in validation.
3. **Eigenbasis-free stability and arithmetic certification.** Because the Cayley step is a rational function of the skew generator, it requires no diagonalization. On a defective Jordan-block generator (`cond(eigvecs) = 3.24e+33`), the CUDA kernel holds residual `1.110e-16` and 100-step parity `4.441e-14`. Empirically, `float32` at `κ = 1e5, gap = 1e-8` gives `state_max_abs_err = 1.210e-04` (`~5.76` digits, `6` orders above the `1e-10` gate) rather than the adversarial worst-case bound `cond × eps_f32 = 8.5e-3`.

Across 20 seeds (`0–19`), all gates in arms `A1–A4` pass with zero verdict flips, the mutation battery catches `6/6` injected faults, and the full `64 → 24 → 8 → 4` tower holds joint norm drift `1.776e-15`.

---

## 1. Introduction and Literature Positioning

Structure-preserving integration has a mature theoretical base, and most claims commonly tested on a new symplectic map are already theorems. As documented in [`docs/prior-art-matrix.md`](prior-art-matrix.md) (all 9/9 identified openings closed), the following are **not** novel results of this study:

- Bounded energy error over exponentially long times for analytic symplectic maps at fixed step (Benettin & Giorgilli 1994; Hairer & Lubich 1997; Reich 1999).
- Exact preservation of quadratic invariants by Cayley / implicit-midpoint / Gauss-Legendre methods (Cooper 1987; Dieci, Russell & Van Vleck 1994).
- Second-order scaling of symmetric splittings and the definition of symplecticity separately from order (Yoshida 1990; Suzuki 1990; Sanz-Serna 1992).
- The fact that a Cayley transform of a skew generator preserves orthogonality and has an eigenvalue `-1` limitation (Helfrich, Willmott & Ye 2017; Maduranga, Helfrich & Ye 2018; Iserles et al. 2000).
- Failure of fixed-step Störmer-Verlet when `dt·ω ≥ 2` and under variable step (Skeel 1993).

What is *not* answered by that literature is where long-time usability breaks down in the stiff, near-degenerate regime (McLachlan & Atela 1992 note stability can be lost without mapping the boundary), whether that boundary is set by dynamics or linear-algebra conditioning (Higham 2002), and whether a compiled GPU implementation certifies the stiff corner without relying on diagonalization. This note reports that empirical map, the controls that make its claims falsifiable, and the failed hypotheses it ruled out.

---

## 2. Protocol, Controls, and Evolution from v2 to v3

### 2.1 Preconditions Before Interpreting Any Gate

Following Iserles (2001), a truncated Cayley expansion need not be time-symmetric, so second-order error scaling (`G3`) cannot be assumed as a symplecticity verdict. Following Sanz-Serna (1992) and Iserles et al. (2000), the harness measures three distinct properties explicitly before evaluating `G3`:

1. **Time symmetry / palindromicity:** `reversibility_err = 5.324e-20`, `is_palindromic = True`.
2. **Orthogonality vs symplecticity:** Both `||MᵀM − I||` and the direct symplectic 2-form residual `||MᵀJM − J||` are reported (`5.324e-20` linear in `A1`; `2.220e-16` nonlinear Jacobian in `A2`, vs `0.00232` on the generic skew control).
3. **Independent nonlinear comparison:** Because Cayley coincides with implicit midpoint on linear problems (Dieci et al. 1994), `A2` enables the quartic term and compares the clutch against implicit midpoint, velocity Verlet, Euler (`G7_neg`), and a non-Hamiltonian skew control (`G7_skew_ctrl`).

### 2.2 Control-Caught Test-Design Faults in Protocol v2

Protocol v2 (`exetasis-peira-protocol-v2.txt`, `harness.py`, `runs/`) is preserved unmodified at commit `ce0d43e` because its controls exposed three specification faults:

- **`G1` (A1):** A fixed `1e-12` drift bound across `N = 10⁵` steps implies a per-step budget of `1e-17`, below `0.5 ulp` in `float64`. Protocol v3 splits `G1` into a rounding drift bound `10·N·eps` (`2.220e-10` at `N = 10⁵`) and a single-step map gate (`1e-15`).
- **`G2` (A2):** Fitting a slope to a running maximum is positive by construction. Protocol v3 replaces it with a two-half ratio `R = max_E(second half) / max_E(first half) <= 2.0`.
- **`A3` / `A5`:** `κ = 100, dt = 0.01` gave `dt·√κ = 0.1`, never crossing the Verlet limit `2.0`. Protocol v3 raises `κ` to `1e5` (`dt·ω = 3.16`, `n_sub = 13` uniform fixed substeps from the maximum eigenvalue of `K` — explicitly noted as *not* a potential-only adaptive step in the sense of Preto & Tremaine 1999).

### 2.3 Mutation Battery (`run_hardening_battery.py`)

To verify that gates catch real defects rather than acting as decoration, six mutations were injected against `runs_v3/hardening/results.json` (`3dd565e34c1aa2864602b3cf13e54e978dae636a03e29d86380ffe2fa80cbd1c`):

| Mutation | Description | Observed Error | Caught By |
|---|---|---|---|
| `M1` | Transpose linear solve | `3.82e-02` | Parity / residual gates |
| `M2` | Flip sign (`-dt`) | `7.63e-02` | `G7_neg` / parity gates |
| `M3` | Drop partial pivoting | `4.44e+14` | All numerical gates |
| `M4` | Swap output halves | `4.02` | All numerical gates |
| `M5` | Single-entry `1e-12` perturbation | `res = 1.00e-12`, `state = 3.82e-12` | `G1_map <= 1e-15`, `G7_pos_res <= 1e-12` (**not** `G1_drift <= 2.22e-10`) |
| `M6` | `float32` in one branch only | `5.21e-05` | Parity / `G1_map` gates |

All `6/6` mutations were caught. Notably, `M5` demonstrates the necessity of keeping `G1_map` separate from `G1_drift`: a `1e-12` bug passes the `2.22e-10` cumulative drift budget on its own.

---

## 3. Validation (Known Properties and Implementation Certification)

These results certify the implementation and reproduce published theorems; they are **not** claimed as discoveries.

### 3.1 Arms A1–A4 Across 20 Seeds (`0–19`, Zero Gate Flips)

Protocol v3 runs on seeds `0–9` (`runs_v3/A1–A3/`, `runs_v3/A4_pass/`) and fresh seeds `10–19` (`runs_v3/fresh_seeds_10_19/A1–A4/`) agree with zero verdict flips:

- **A1 (linear, `N = 10⁵`, 20 seeds):** `G1_drift` spans `5.791e-12` to `5.867e-12` (`≤ 2.220e-10`); `G1_map` spans `5.551e-17` to `4.441e-16` (`≤ 1.0e-15`); Euler `G7_neg` fails `20/20`.
- **A2 (quartic nonlinear, `N = 10⁴`, 3 `dt`, 20 seeds):** Two-half ratio `R` at `dt = 0.01` spans `0.872` to `1.236` (`0.722` to `1.236` across all 60 runs, gate `≤ 2.0`); `G3` order mean `2.047` (per-seed `2.000` to `2.170`; 10-seed block means `2.032` to `2.062`); Euler `G7_neg` fails `60/60`, skew control fails `60/60`.
- **A3 (stiff `κ = 1e5, gap = 1e-6`, `dt·ω = 3.16`, `n_sub = 13`, 20 seeds):** Regularized clutch `max_rel_energy_err` spans `1.577e-03` to `1.473e-02`, matching regularized Verlet (`1.577e-03` to `1.473e-02`, `20/20` within `2×`); unregularized runs diverge and `dt×10` fails `20/20`.
- **A4 (`sm_120` `float64` CUDA kernel, 20 seeds):** `G5 = 4.441e-16` (`≤ 1.0e-10`), `G7_pos = 0.0`, `G7_neg = 0.0711`, `G8 = PASS`. (The pre-ownership historical record remains in `runs_v3/A4/` as `BLOCKED`.)

### 3.2 Long-Horizon `A2` and Störmer-Verlet Limit

- **Long-horizon `A2` (`a2_long_horizon.py`, `dt = 0.05, λ = 1.0`):** At `T = 1,000` (`N = 20,000`, seeds `0–9`), `R = 0.968–1.062`, `norm_step <= 6.73e-16`, Jacobian `||MᵀJM − J|| <= 3.33e-16`; Euler fails `10/10`. Deep probe at `T = 5,000` (`N = 100,000`, seed `0`): `clutch_E = 8.767e-04`, `R = 1.008`, `norm_step = 5.85e-16` (`runs_v3/A2_long_horizon/results.json`).
- **Störmer-Verlet limit (`a5_bisect_df.py`, `4b4e711`):** Fine bisection of the `D → F` failure boundary lands at **`dt·√κ ∈ [1.975, 2.000]`** (grid half-width `±0.0125`) at both `κ = 1e3` (`0/10 → 10/10` fail) and `κ = 1e4` (`0/10 → 9/10` fail, `10/10` at `2.025`), confirming the clutch step reduces to the known linear stability limit `dt·ω < 2`.

### 3.3 `n`-Body Regime Map (`A6`) and Dimension Tower (`64 → 24 → 8 → 4`)

- **Arm `A6` (`a6_nbody.py`, `n ∈ {2, 4, 8, 16}`, `λ ∈ {0.01, 0.1, 1.0, 10.0}`, `T = 10.0`, seeds `0–9`):** `16/16` cells pass (`160/160` Verlet positive controls, `160/160` Euler negative controls). Median clutch/Verlet energy-error ratio is `0.127–0.267` at `λ = 0.01`, `0.713–0.857` at `λ = 1.0`, and `0.962–0.979` at `λ = 10.0` — strong advantage in the harmonic-stiffness regime, negligible at `λ = 10`.
- **Dimension chain (`run_hardening_battery.py`):** Per-stage joint norm drift `1.90e-16`, `3.06e-16`, `2.64e-16` (`grads_finite = True`); end-to-end `NestedDimensionalClutchTower(4, 8, 24, 64)` holds `max_norm_drift = 1.776e-15` (**PASS**).

### 3.4 Compiled `sm_120` `float64` CUDA Kernel Parity (`csrc/fused_cayley_solve_d.cu`)

`tests/test_cayley_solve_batched.py` (`T1–T9`, including `T8` forced full row swap at `4.441e-16` and `T9` zero-pivot `ValueError` via `singular_flag`) and the full suite (`18/18`) pass (`runs_v3/A4_cuda_d/results.json`):

| Case | `cond(I − dt/2·Ω_K)` | 1-step Parity | 1,000-step Parity | Budget | Status |
|---|---:|---:|---:|---:|---|
| `unit_J` | `1.000e+00` | `4.441e-16` | `5.906e-14` | `2.220e-12` | **PASS** |
| `stiff_1e3` (`κ=1e3, gap=1e-6`) | `2.630e+01` | `5.329e-15` | `1.194e-12` | `5.841e-11` | **PASS** |
| `stiff_1e4` (`κ=1e4, gap=1e-6`) | `2.002e+03` | `3.553e-14` | `3.254e-12` | `4.444e-09` | **PASS** |
| `stiff_1e5_g1e8` (`κ=1e5, gap=1e-8`) | `7.143e+04` | `1.705e-13` | `2.208e-11` | `1.586e-07` | **PASS** |

---

## 4. Findings

### 4.1 The Usability Law: `med_E = C · (dt·√κ)²`

At `κ = 1e3, gap = 1e-6, g = 0.05`, the usability boundary (`P → D`) sits more than four times below the Störmer-Verlet stability limit (`dt·√κ = 0.52` vs `2.000`). Across five independent physical integration times spaced geometrically over two decades (`T ∈ [1, 100]`, 100 disjoint seeds per point, 500 independent trajectories total; `a5_t_exponent.py`, `9bda5b4`), the median relative energy error at `dt·√κ = 0.52` defines a stationary `50/50` contour:

| `T` | `N` | Disjoint Seeds | `med_E` [95% bootstrap CI] | `C = med_E / (dt·√κ)²` | `P/D/F` |
|---:|---:|---|---|---:|---|
| `1.00` | `61` | `0–99` | `5.055e-02` `[3.825e-02, 5.702e-02]` | `0.1869` | `50/50/0` |
| `3.16` | `192` | `100–199` | `4.702e-02` `[4.232e-02, 5.345e-02]` | `0.1739` | `52/48/0` |
| `10.00` | `608` | `200–299` | `4.501e-02` `[4.040e-02, 5.489e-02]` | `0.1664` | `54/46/0` |
| `31.62` | `1923` | `300–399` | `4.953e-02` `[4.408e-02, 5.608e-02]` | `0.1832` | `52/48/0` |
| `100.00` | `6081` | `400–499` | `5.145e-02` `[4.523e-02, 5.924e-02]` | `0.1903` | `49/51/0` |

Quoted directly from these five independent points (not from a global fit), **`C ≈ 0.180`** (range `0.166–0.190`, sample mean `0.1801 ± 0.0089`).

### 4.2 `T`-Invariance and Bound on Secular Drift

A weighted least-squares log-log fit of `med_E(T)` against `T` across the five independent points gives:

- **Rescaled (`√(χ²/dof) = √(1.70/3) = 0.752`):** **`α = 0.0132 ± 0.0156`**, 95% CI **`[-0.0174, +0.0439]`** (`α ≤ 0.044`).
- **Unscaled bootstrap (conservative):** `α = 0.0132 ± 0.0208`, 95% CI `[-0.0275, +0.0539]` (`α ≤ 0.054`).
- **`t` vs `α = 0`:** `0.637` (consistent with zero secular drift).

![med_E(T) vs T log-log with WLS fit and T^0.5 reference](../figures/fig2_t_exponent.svg)

### 4.3 Generalization of `C` Across `λ` and `n`

At fixed off-contour `dt·√κ = 0.25` (`κ = 1e3, gap = 1e-6, T = 10.0`, 30 seeds per point; `a5_c_generalize.py`):

- **`λ` sweep (`n = 6`):** `λ = 0.0 → C = 0.1969 [0.1619, 0.2268]`, `λ = 0.1 → 0.1556 [0.0939, 0.2221]`, `λ = 1.0 → 0.1511 [0.1226, 0.1817]`, `λ = 10.0 → 0.1665 [0.1276, 0.2201]`. **No significant variation in `C` is detected across `λ` (all 95% CIs overlap), including pure harmonic `λ = 0`**, consistent with the amplitude being set primarily by harmonic stiffness splitting rather than the quartic term.
- **`n` sweep (`λ = 1.0`):** `n = 4 → 0.2390 [0.1881, 0.2445]`, `n = 6 → 0.1511 [0.1226, 0.1817]`, `n = 8 → 0.1598 [0.1321, 0.1830]`, `n = 12 → 0.1449 [0.1061, 0.1732]`.
- *Flagged quirk (`n = 2`):* Excluded from comparison because `build_K_stiff_gap(2, 1000, 1e-6)` pins both eigenvalues to `[1.0, 1.0 + 1e-6]`, yielding `κ ≈ 1` (`C = 0.0003`).

![C = med_E / (dt*sqrt(kappa))^2 across lambda and n](../figures/fig3_c_generalize.svg)

### 4.4 Eigenbasis-Free Behavior on Defective Generators and `-1` Pole Proximity

- **Defective Jordan-block generator (`run_hardening_battery.py`):** Any method relying on eigendecomposition fails when `Ω` is defective. Because the Cayley transform is a rational function of `Ω`, it requires no eigenbasis: on a confirmed defective generator with `cond(eigvecs) = 3.24e+33`, the `sm_120` CUDA kernel holds `res_def = 1.110e-16`, 1-step parity `8.882e-16`, and 100-step parity `4.441e-14`.
- **Eigenvalue `-1` pole sweep (`a5_pole_sweep.py`, opening `#9`):** Sweeping `dt·√κ ∈ [0.5, 200.0]` at `κ = 1e3` and `κ = 1e5`, even at the extreme corner (`κ = 1e5, dt·√κ = 200.0`, `min |eig + 1| = 1.9999e-02`, `cond(I − dt/2·Ω_K) = 9.999e+04`), the kernel holds `res_def = 1.82e-12`, `res_symp = 1.48e-12`, and 1-step parity `8.08e-12`.

### 4.5 Gate-Dependent Threshold (Descriptive, Not Predictive)

For an energy tolerance `g`, the law implies `dt·√κ = √(g / C)` (`0.527` at `g = 0.05, C = 0.180`). Because `C = 0.180` was measured *at* the contour `dt·√κ = 0.52`, this relation is a consistency identity rather than an independent prediction. The off-contour measurement (`dt·√κ = 0.25, C = 0.151 [0.1226, 0.1817]`) implies `[0.525, 0.639]`, consistent with the contour's own grid resolution (`0.52 ± 0.11`, per-seed mean `0.5229`, std `0.110`, brackets `[0.433, 0.658]`).

---

## 5. Ruled-Out Explanations

1. **`med_E ∝ √T` scaling (`α = 0.5`, boundary `∝ T^(-0.25)`) — ruled out at `23.4σ` (unscaled SE).** WLS `t = -23.44` against `α = 0.5` using the unscaled bootstrap SE `0.0208` (`31.2σ` rescaled). Because the boundary satisfies `dt·√κ = √(g/C)`, if `med_E ∝ T^α` then `C ∝ T^α` and the boundary shifts as `T^(-α/2)`. At `α = 0.5` (`T^(-0.25)`), moving from `T = 1` to `T = 100` shifts the boundary by a factor of `100^(-0.25) = 1/3.162`, from `0.52` down to `~0.164`, whereas the observed split stays `50/50 → 49/51` at `0.52`.
2. **Matrix conditioning (`cond_K` / `cond(I − dt/2·Ω_K)`) as the driver — bounded below one grid step.** Varying `κ` at fixed `dt` left `cond_K` and `dt·√κ` perfectly collinear. Holding `κ` fixed and sweeping `dt` at constant physical time `T = 10.0` (`a5_deconfound.py`, `d948656`) breaks that collinearity: both `κ = 1e3` and `κ = 1e4` flip `P → D` (`0.351 → 0.534`) and `D → F` (`1.874 → 2.848`) at the same grid step. The `4/10` vs `1/10` pass split at `0.534` is `z = 1.55, p = 0.12` (midpoint diff `0.068 ± 0.041`, `t = 1.66`): no conditioning effect detected at `n = 10` seeds. Because `cond(I − dt/2·Ω_K)` rises `6.3×–10.0×` between `κ = 1e3` and `κ = 1e4` at fixed `dt·√κ`, this is a quantitative **bound**, not a null: any conditioning effect is smaller than what a `10×` jump produces.

![Pass fraction vs dt*sqrt(kappa) at fixed kappa=1e3 and 1e4](../figures/fig1_deconfound.svg)

| `dt·√κ` | `cond(I − dt/2·Ω_K)`, `κ = 1e3` | `cond(I − dt/2·Ω_K)`, `κ = 1e4` | Ratio |
|---:|---:|---:|---:|
| `0.1000` | `4.254e+00` | `2.690e+01` | `6.32` |
| `0.3511` | `3.181e+01` | `3.009e+02` | `9.46` |
| `0.5337` | `6.832e+01` | `6.665e+02` | `9.76` |
| `0.8111` | `1.430e+02` | `1.414e+03` | `9.89` |
| `1.8738` | `4.685e+02` | `4.676e+03` | `9.98` |
| `2.8480` | `6.704e+02` | `6.698e+03` | `9.99` |
| `10.0000` | `9.616e+02` | `9.615e+03` | `10.00` |

*(Full 12-row table in [`RESULTS.md`](../RESULTS.md).)*

3. **Original `cond_lhs` / `min_dist_to_minus_one` check — vacuous.** In `harness.py` (`ce0d43e`) and `harness_v3.py` (`13f2e49`), both diagnostics were evaluated on the fixed operator `Omega = J` instead of `Omega_K`. A perturbation check (`κ: 10 → 1e4`, `gap: 1e-6 → 1e-1`) left `cond(I − dt/2·J) = 1.0000000000000002` unchanged while `cond(I − dt/2·Ω_K)` moved `1.046 → 2.002e3`. Conditioning exclusion therefore rests solely on the fixed-`κ` `dt` sweep above.

---

## 6. Precision and Bit-Exactness Analysis

- **Empirical `float32` vs worst-case bound (`κ = 1e5, gap = 1e-8`):** The worst-case bound `cond(I − dt/2·Ω_K) × eps_f32 = 7.143e4 × 1.192e-7 = 8.5e-3` (~2 digits) bounds adversarial perturbations, not random states. Empirically, `float32` yields `state_max_abs_err = 1.210e-04`, `row_rel_err_max = 1.752e-06` (`~5.76` digits), and `matrix_C_rel_err = 1.261e-07` — still **six orders of magnitude above `A4`'s `1e-10` gate**, which is the empirical basis for requiring `float64` (Option B).
- **CUDA `sm_120` vs CPU `float64` bit-exactness:** The two paths are not bit-identical (FMA / reduction order). Across stiffness cases, `median_ulp = 1` everywhere and both `p99_ulp` (`7 → 8 → 41`) and `max_abs` (`3.55e-15 → 2.84e-14 → 2.27e-13`) grow monotonically:
  - `unit_J`: `92.2%` identical, `max_ulp = 1`, `max_abs = 4.44e-16`
  - `stiff_1e3`: `49.9%` identical, `max_ulp = 189` at `(0, 1)` (`|val| = 4.67e-3`, `|diff| = 1.64e-16`), `p99_ulp = 7`
  - `stiff_1e4`: `46.5%` identical, `max_ulp = 20` at `(30, 4)` (`|val| = 0.341`, `|diff| = 1.11e-15`), `p99_ulp = 8`
  - `stiff_1e5_g1e8`: `29.3%` identical, `max_ulp = 705` at `(17, 6)` (`|val| = 5.73e-4`, `|diff| = 7.64e-17`), `p99_ulp = 41`
  The non-monotonic `max_ulp` (`189` vs `20`) arises solely from the worst-ULP element landing on a small-magnitude cancellation entry.

---

## 7. Limitations and Scope Boundaries

- **Contour resolution:** `dt·√κ = 0.52` is bracketed to `±0.11` on the deconfounding grid.
- **Off-contour test of `C`:** `C` generalization was measured at a single off-contour point (`dt·√κ = 0.25`); testing across a wider grid of `(dt·√κ, g)` would make `√(g/C)` genuinely predictive.
- **Regularization class:** `A3` uses uniform fixed substepping from `λ_max(K)`, not a potential-only adaptive step in the class of Preto & Tremaine (1999).
- **Flagged excluded cell:** `T = 1, dt·√κ = 1.80` in the preliminary `T`-scaling sweep (`a5_t_scaling.py`, `6040715`) had `T/dt = 17.57 < 20`, was clamped to `N = 20` (`actual_T = 1.138`), and is excluded from fits of `C`.
- **Throughput regime:** Measured on RTX 5060 Ti (`sm_120`, `runs_v3/bench_throughput/results.json`, `fb9178e013715c264b82589824d68bd39abd3d50b26a0d617e4d382c9f54d163`): the custom `float64` CUDA kernel beats PyTorch GPU LU at small/medium batches (`D ≤ 12, B ≤ 1024`: `1.44×–1.92×`), while PyTorch GPU LU is `2.5×–3.5×` faster at `B = 16384` (`D = 12, 24`). Amortized apply-only (`D = 12, B = 16384`) runs at `0.7188 ms` (`2.28e+07 rows/s`). `float32` LU + `float64` iterative refinement is not yet implemented.
- **No modeling claim:** This study certifies numerical properties of the integrator only; it makes no claim about downstream physical or ML task performance.

---

## 8. Reproducibility and Artifact Manifest

All numbers trace to committed artifacts on `origin/main` (consolidated 47-row master ledger at `runs_v3/ledger.csv`, SHA-256 `e3d7b568e5fb262847ce0bfe5743d7b890756a77ca44bc42540bbe4760fc19f6`):

| Artifact | Commit | SHA-256 |
|---|---|---|
| `runs_v3/A1/results.json` (seeds `0–9`) | `13f2e49` | `cd3538f3b346a74c8ef6b880b08c7d0a5e382e7e38f5566ef2a00a49fa081f4f` |
| `runs_v3/A2/results.json` (seeds `0–9`) | `13f2e49` | `4da5788cb32b7a9743ce598dae430beb560128680e5b3bba61ccf57851245899` |
| `runs_v3/A3/results.json` (seeds `0–9`) | `13f2e49` | `bccd13f00c7f80bc1db0b4e7fc7255d26a21c8bd6c707859f16ba47eb6b0f9fa` |
| `runs_v3/A5_deconfound/results.json` | `d948656` | `cf6af2481251007212cdf9d89bbfd578d9ac4ac056683cfffc916a23112339e4` |
| `runs_v3/A5_t_exponent/results.json` | `9bda5b4` | `8f1590800eadd45b05f5a63e2f40374dad0801ccd83a9ed383373bf917ed1ace` |
| `runs_v3/A5_c_generalize/results.json` | `66e281e` | `17b1fa4767d75b54f11cf013eddc62931476638fe512f56be706f2a5653ee6ae` |
| `runs_v3/A6_nbody/results.json` | `66e281e` | `683e69b789488eb581e044b88ec3607c57247299087c07d44380bff91f93075d` |
| `runs_v3/A4_cuda_d/results.json` | `c9fbcb8` | `890acc710643326512b1903411994aa64753f4fd0a82837b2a8c35915f1ef8ac` |
| `runs_v3/A2_long_horizon/results.json` | `a0f9aae` | `721e3c0a0253d049a903feeb4cdeab1ba4190e95c2855b19446944f9447f8e90` |
| `runs_v3/A5_pole_sweep/results.json` | `a0f9aae` | `38902243a25c7be384f07ea36b734088486582211941def53e13d1e95792798a` |
| `runs_v3/hardening/results.json` | `93653d3` | `3dd565e34c1aa2864602b3cf13e54e978dae636a03e29d86380ffe2fa80cbd1c` |
| `runs_v3/fresh_seeds_10_19/A1/results.json` | `93653d3` | `c951ca0b9a4a2514feecbaa06495ea52e4b5d9030bb8736fa09ab2fc8aef45c5` |
| `runs_v3/fresh_seeds_10_19/A2/results.json` | `93653d3` | `62293d77a369cfcf54b790f050f0da266f646f0d4aa99768eee199e868bfa139` |
| `runs_v3/fresh_seeds_10_19/A3/results.json` | `93653d3` | `eb9813e4cf688e118414c130fffa24921ace7e2313ae01a645e41519e2efc5f5` |
| `runs_v3/fresh_seeds_10_19/A4/results.json` | `93653d3` | `fcc442213cf0531d415b746525122b40d628a65c6927dcca81488be3013f5860` |

---

## References

*(Every citation below was opened and verified in [`docs/prior-art-matrix.md`](prior-art-matrix.md).)*

- Benettin, G., & Giorgilli, A. (1994). On the Hamiltonian interpolation of near-to-the-identity symplectic mappings with application to symplectic integration algorithms. *J. Stat. Phys.* 74, 1117. [doi:10.1007/BF02188219](https://doi.org/10.1007/BF02188219)
- Cooper, G. J. (1987). Stability of Runge-Kutta methods for trajectory problems. *IMA J. Numer. Anal.* 7, 1. [doi:10.1093/imanum/7.1.1](https://doi.org/10.1093/imanum/7.1.1)
- Dieci, L., Russell, R. D., & Van Vleck, E. S. (1994). Unitary integrators and applications to continuous orthonormalization techniques. *SIAM J. Numer. Anal.* 31, 261. [doi:10.1137/0731014](https://doi.org/10.1137/0731014)
- Hairer, E., & Lubich, C. (1997). The life-span of backward error analysis for numerical integrators. *Numer. Math.* 76, 441. [doi:10.1007/s002110050271](https://doi.org/10.1007/s002110050271)
- Helfrich, K., Willmott, D., & Ye, Q. (2017). Orthogonal recurrent neural networks with scaled Cayley transform. [arXiv:1707.09520](https://arxiv.org/abs/1707.09520)
- Higham, N. J. (2002). *Accuracy and Stability of Numerical Algorithms* (2nd ed.). SIAM. *(Referenced in `docs/prior-art-matrix.md` §"Your gates against the table" and §"What is closed".)*
- Iserles, A. (2001). On Cayley-transform methods for the discretization of Lie-group equations. *Found. Comput. Math.* 1, 129. [doi:10.1007/s102080010003](https://doi.org/10.1007/s102080010003)
- Iserles, A., Munthe-Kaas, H. Z., Nørsett, S. P., & Zanna, A. (2000). Lie-group methods. *Acta Numerica* 9, 215. [doi:10.1017/S0962492900002154](https://doi.org/10.1017/S0962492900002154)
- Maduranga, K. D. G., Helfrich, K. E., & Ye, Q. (2018). Complex unitary recurrent neural networks using scaled Cayley transform. [arXiv:1811.04142](https://arxiv.org/abs/1811.04142)
- McLachlan, R. I., & Atela, P. (1992). The accuracy of symplectic integrators. *Nonlinearity* 5, 541. [doi:10.1088/0951-7715/5/2/011](https://doi.org/10.1088/0951-7715/5/2/011)
- Preto, M., & Tremaine, S. (1999). A class of symplectic integrators with adaptive time step for separable Hamiltonian systems. *Astron. J.* 118, 2532. [doi:10.1086/301102](https://doi.org/10.1086/301102)
- Reich, S. (1999). Backward error analysis for numerical integrators. *SIAM J. Numer. Anal.* 36, 1549. [doi:10.1137/s0036142997329797](https://doi.org/10.1137/s0036142997329797)
- Sanz-Serna, J. M. (1992). Symplectic integrators for Hamiltonian problems: an overview. *Acta Numerica* 1, 243. [doi:10.1017/s0962492900002282](https://doi.org/10.1017/s0962492900002282)
- Skeel, R. D. (1993). Variable step size destabilizes the Störmer/leapfrog/Verlet method. *BIT* 33, 172. [doi:10.1007/BF01990352](https://doi.org/10.1007/BF01990352)
- Suzuki, M. (1990). Fractal decomposition of exponential operators with applications to many-body theories and Monte Carlo simulations. *Phys. Lett. A* 146, 319. [doi:10.1016/0375-9601(90)90962-n](https://doi.org/10.1016/0375-9601(90)90962-n)
- Yoshida, H. (1990). Construction of higher order symplectic integrators. *Phys. Lett. A* 150, 262. [doi:10.1016/0375-9601(90)90092-3](https://doi.org/10.1016/0375-9601(90)90092-3)
