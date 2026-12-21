# Exetasis Peira — Validation Results

**Provenance:** forked from `Stratum-Research-Group/imf@334d889a0d06ef8182ac00628080c94ebd721865`; the clutch now lives in `clutch/` and `csrc/` and belongs to this repository. Its files and SHA-256 hashes are recorded in [`clutch/PROVENANCE.json`](clutch/PROVENANCE.json) (Gate **G8** — PASS across every run).

Protocol v2 (`exetasis-peira-protocol-v2.txt`, `harness.py`, `runs/`) is preserved unmodified at commit `ce0d43e` as the evidence that exposed three test-design faults caught by the controls. All results below are traceable to their scripts, commits, and SHA-256 artifact hashes. Artifact `commit` fields record the parent commit of the commit that contains the artifact, by construction.

---

## Summary of Main Result (Four Parts)

1. **Amplitude law:** `med_E = C · (dt·√κ)²` with **`C ≈ 0.180`** (range `0.166–0.190`; `0.1801 ± 0.0089` sample std across the **five independent `T` points** — quoted directly from those five independent points, not from a global fit).
2. **`T`-invariance and secular-drift bound:** Across a `100×` span in physical integration time (`T ∈ [1, 100]`), the WLS log-log fit on 500 independent trajectories (100 disjoint seeds per `T`) gives:
   - **`α = 0.0132 ± 0.0156`** (`χ²/dof = 1.70 / 3 = 0.566`, rescaled by `√0.566 = 0.752`), 95% CI **`[-0.0174, +0.0439]`**, i.e., **`α ≤ 0.044`**.
   - Unscaled bootstrap estimate (conservative by `~1/0.752`): `α = 0.0132 ± 0.0208`, 95% CI `[-0.0275, +0.0539]` (`α ≤ 0.054`).
   - `t` vs `0` = `0.637` (consistent with zero secular drift).
3. **Gate-dependent usability threshold (descriptive, not predictive):** For any energy tolerance `g`, the boundary is `dt·√κ = √(g / C)`. Because `C` is measured at the contour itself (`dt·√κ = 0.52`, where `med_E ≈ g = 0.05`), this relation reproduces the contour by construction and is a consistency identity rather than an independent prediction. The first off-contour measurement (`dt·√κ = 0.25`, `C = 0.151 [0.1226, 0.1817]`, `runs_v3/A5_c_generalize/results.json`) implies a threshold in `[0.525, 0.639]`, consistent with the observed contour but not yet a test of it.

   The contour itself is only bracketed to `0.52 ± 0.11` on the `dt·√κ` grid (per-seed mid, `mean 0.5229`, `std 0.110`, brackets `[0.433, 0.658]`, `runs_v3/A5_deconfound/results.json`), so the agreement between `0.527` and the contour should be quoted as consistency within the contour's own resolution, not as a match to 1%.
4. **Validation (separate from findings):** The `D → F` failure boundary reproduces the analytical Stormer-Verlet linear stability limit **`dt·√κ ∈ [1.975, 2.000]`** (grid half-width `±0.0125`) at both `κ = 1e3` (`0/10 → 10/10` fail) and `κ = 1e4` (`0/10 → 9/10` fail, `10/10` at `2.025`).

### Operational Definition of the Boundary

At `dt·√κ = 0.52` (`κ = 1e3`, `gap = 1e-6`, `g = 0.05`), the `P/D` split is **50/50** and stays flat across two decades of physical time `T`:

| `T` | `N` | Disjoint Seeds | `med_E` [95% bootstrap CI] | `C = med_E / (dt·√κ)²` | `P/D/F` |
|---:|---:|---|---|---:|---|
| `1.00` | `61` | `0–99` | `5.055e-02` `[3.825e-02, 5.702e-02]` | `0.1869` | `50/50/0` |
| `3.16` | `192` | `100–199` | `4.702e-02` `[4.232e-02, 5.345e-02]` | `0.1739` | `52/48/0` |
| `10.00` | `608` | `200–299` | `4.501e-02` `[4.040e-02, 5.489e-02]` | `0.1664` | `54/46/0` |
| `31.62` | `1923` | `300–399` | `4.953e-02` `[4.408e-02, 5.608e-02]` | `0.1832` | `52/48/0` |
| `100.00` | `6081` | `400–499` | `5.145e-02` `[4.523e-02, 5.924e-02]` | `0.1903` | `49/51/0` |

`0.52` is a genuine probability-one-half contour across `T ∈ [1, 100]`, not an arbitrary bracket midpoint.

---

## Ruled-Out Explanations (and What Killed Each)

1. **`med_E ∝ √T` scaling (`α = 0.5`, boundary `∝ T^(-0.25)`) — ruled out at `23.4σ` (unscaled SE):**
   - WLS `t`-stat vs `α = 0.5` is **`-23.44`** (unscaled bootstrap SE `0.0208`; `31.2σ` with rescaled SE `0.0156`). Since `dt·√κ = √(g/C)` and `C ∝ T^α`, `α = 0.5` shifts the boundary as `T^(-0.25)`: over `T = 1 → 100` a factor of `3.162`, from `0.52` down to `~0.164`, not keeping `P/D` at `50/50 → 49/51`.
   - Source: `a5_t_exponent.py` (`9bda5b4`), `runs_v3/A5_t_exponent/results.json` (`8f1590800eadd45b05f5a63e2f40374dad0801ccd83a9ed383373bf917ed1ace`).
2. **Matrix conditioning (`cond_K`) as the driver — ruled out by orthogonal `dt` sweep at fixed `κ`:**
   - Varying `κ` at fixed `dt` left `cond_K` and `dt·√κ` perfectly collinear. Holding `κ` fixed and sweeping `dt` at constant physical time `T = 10.0` broke that collinearity: both **`κ = 1e3` (`cond_K = 1e3`)** and **`κ = 1e4` (`cond_K = 1e4`)** flip `P → D` at the exact same grid step (`0.351 → 0.534`, with `0.811` all `D`) and flip `D → F` at the exact same grid step (`1.874 → 2.848`). This does not hold the conditioning of the inverted operator fixed: at fixed `dt·√κ`, `cond(I - dt/2·Ω_K)` is `6.3×` to `10×` larger on the `κ = 1e4` slice than on the `κ = 1e3` slice (table below). The claim is therefore a bound, not a null: a `10×` change in `cond(I - dt/2·Ω_K)` at fixed `dt·√κ` does not move either boundary, so any conditioning effect is smaller than what a `10×` change produces.
   - The `4/10` vs `1/10` pass split at `0.534` is **`z = 1.55, p = 0.12`** (mean midpoint diff `0.068`, `SE = 0.041`, `t = 1.66`): no conditioning effect detected at `n = 10` seeds.

| `dt·√κ` | `cond(I - dt/2·Ω_K)`, `κ = 1e3` | `cond(I - dt/2·Ω_K)`, `κ = 1e4` | ratio |
|---:|---:|---:|---:|
| `0.1000` | `4.254e+00` | `2.690e+01` | `6.32` |
| `0.1520` | `7.599e+00` | `5.939e+01` | `7.82` |
| `0.2310` | `1.507e+01` | `1.336e+02` | `8.87` |
| `0.3511` | `3.181e+01` | `3.009e+02` | `9.46` |
| `0.5337` | `6.832e+01` | `6.665e+02` | `9.76` |
| `0.8111` | `1.430e+02` | `1.414e+03` | `9.89` |
| `1.2328` | `2.768e+02` | `2.755e+03` | `9.95` |
| `1.8738` | `4.685e+02` | `4.676e+03` | `9.98` |
| `2.8480` | `6.704e+02` | `6.698e+03` | `9.99` |
| `4.3288` | `8.244e+02` | `8.241e+03` | `10.00` |
| `6.5793` | `9.156e+02` | `9.154e+03` | `10.00` |
| `10.0000` | `9.616e+02` | `9.615e+03` | `10.00` |

   Computed with `build_K_stiff_gap(n=6, kappa, 1e-6)` and `dt = grid/sqrt(kappa)`, matching `a5_deconfound.py`.
   - Source: `a5_deconfound.py` (`d948656`), `runs_v3/A5_deconfound/results.json` (`cf6af2481251007212cdf9d89bbfd578d9ac4ac056683cfffc916a23112339e4`).
3. **Original `cond_lhs` / `min_dist_to_minus_one` exclusion check — vacuous:**
   - In `harness.py` (`ce0d43e`) and `harness_v3.py` (`13f2e49`), `cond_lhs` and `min_dist_to_minus_one` were evaluated on the **fixed** reference operator `Omega = J`, not the stiffness-coupled operator `Omega_K = [[0, -K], [I, 0]]`.
   - Perturbation check (`κ: 10 → 1e4`, `gap: 1e-6 → 1e-1`): `cond(I - dt/2·J)` remained identically `1.0000000000000002` and `min_dist_to_minus_one(J)` remained `1.999975`, whereas `cond(I - dt/2·Ω_K)` moved `1.046 → 2.002e3` and `min_dist_to_minus_one(Ω_K)` moved `1.999750 → 1.788854` (`7.143e4` and `1.069045` at `κ = 1e5, gap = 1e-8`). Note `cond(Ω_K) = cond(K) = κ` exactly, while `cond(I - dt/2·Ω_K)` is larger because `Ω_K` is not normal; the two are not interchangeable.
   - The exclusion of conditioning rests on the fixed-`κ` `dt` sweep above, **not** on `cond_lhs(J)`.

---

## Flagged / Excluded Cell

- In the earlier `T`-scaling sweep (`a5_t_scaling.py`, `6040715`, `runs_v3/A5_t_scaling/results.json`), the cell **`T = 1, dt·√κ = 1.80`** had raw `T / dt = 17.57 < 20` and was clamped to `N = 20` (`actual_T = 1.138`). It did not affect the `P → D` bracket (`0.38 → 0.52`), and it is **excluded from fits of `C`**.

---

## Protocol v3 Arm Summary (`harness_v3.py`, `13f2e49`)

| Arm | Gate Outcome | Key Measurement | `results.json` SHA-256 |
|---|---|---|---|
| **A1** (100k steps, `0–9`) | `G1_drift`, `G1_map`, `G7`, `G8`: **PASS** | `max_rel_norm2_err = 5.846e-12 <= 2.220e-10` (`10·10⁵·eps`); single-step `map_err = 4.441e-16 <= 1e-15` | `cd3538f3b346a74c8ef6b880b08c7d0a5e382e7e38f5566ef2a00a49fa081f4f` |
| **A2** (10k steps, 3 `dt`, `0–9`) | `G2`, `G3`, `G7`, `G8`: **PASS** | Two-half ratio `R = 0.872–1.096 <= 2.0`; `order = 2.0322` (`is_palindromic = True`); Euler blew up `10/10` at `dt = 0.01`; skew control failed `30/30` | `4da5788cb32b7a9743ce598dae430beb560128680e5b3bba61ccf57851245899` |
| **A3** (10k steps, `κ=1e5`, `gap=1e-6`, `0–9`) | `G4`, `G7`, `G8`: **PASS** | `dt·ω = 3.16`, `n_sub = 13`; unregularized clutch & Verlet blew up `10/10`; regularized clutch matched Verlet to 4 sig figs (`1.577e-03–1.462e-02`) | `bccd13f00c7f80bc1db0b4e7fc7255d26a21c8bd6c707859f16ba47eb6b0f9fa` |
| **A4** (`--backend gpu`, `0–9`) | `G5`: **BLOCKED** in v3 record; **PASS** in-repo (see A4 / G5 CUDA Parity) | Historical v3 record (`runs_v3/A4/`, before the clutch moved into this repository); in-repo `sm_120` `float64` kernel passes `G5` at `4.441e-16` (`runs_v3/A4_pass/`); `G7_pos`, `G7_neg`, `G8`: **PASS** | `5941b13baf52bc89bef831e871a0e9360922c7a717762624fcdeac846c1777de` |
| **A5** (`κ∈[1e-3,1e5]`, `0–2`) | `G6`, `G7`, `G8`: **PASS** | Coarse grid (`P → D` between `1.668e3` and `1.292e4`, `±0.444` in `log10(κ)`); superseded for attribution by `a5_deconfound.py`, `a5_bisect_df.py`, `a5_t_exponent.py` | `84c998741ab99834ff74d87b79ca5c61b609158bad3d3cf273ee210e6c8b5e3e` |

---

## A4 / G5 CUDA Parity (Closed)

- **A4 / G5 (in-repo, `csrc/fused_cayley_solve_d.cu`):** **PASS** on the compiled `sm_120` `float64` CUDA kernel (`clutch.cuda_clutch_op.fused_cayley_solve_batched`, `make -C csrc`). The clutch files are this repository's own; G8 records their hashes in `clutch/PROVENANCE.json`. Historical v2/v3 runs remain recorded as `BLOCKED` in `runs/` and `runs_v3/A4/`. Precision decision: **Option B (float64/double path required)** so the gate certifies the stiff regime tested by A3/A5 (`κ = 1e5, gap = 1e-8`). Empirically, a `float32` solve at `κ = 1e5, gap = 1e-8` gives `state_max_abs_err = 1.210e-04` (`row_rel_err_max = 1.752e-06`, `~5.76` digits; `matrix_C_rel_err = 1.261e-07`), which is still **six orders of magnitude over A4's `1e-10` gate**. The worst-case bound `cond(I − dt/2·Ω_K) × eps_f32 = 7.143e4 × 1.192e-7 = 8.5e-3` (~2 digits) is an upper bound on adversarial perturbations, not the expected error on random states. If throughput is ever needed, use iterative refinement on a float32 factor with a float64 residual rather than weakening A4 to float32-only.
- **A4 reference GPU parity (RTX 5060 Ti, `cuda_cayley_ref.py`, `run_a4_parity.py`, float64 vs numpy float64):** **PASS across all four stiffness cases (`unit_J` through `κ = 1e5, gap = 1e-8`)**, each with live `G7_pos` (residual, orthogonality/symplecticity, 120-term series where `ρ(X) < 0.9`, and `1e-8` perturbation sensitivity) and `G7_neg` (flipped `-dt`) controls:
  - `unit_J` (`cond(I - dt/2·J) = 1.000e+00`): 1-step `4.441e-16`, 1,000-step `3.331e-14` (budget `2.220e-12`) — **PASS**
  - `stiff_1e3` (`κ=1e3, gap=1e-6`, `cond(I - dt/2·Ω_K) = 2.630e+01`): 1-step `5.329e-15`, 1,000-step `1.386e-12` (budget `5.841e-11`) — **PASS**
  - `stiff_1e4` (`κ=1e4, gap=1e-6`, `cond(I - dt/2·Ω_K) = 2.002e+03`): 1-step `2.842e-14`, 1,000-step `3.425e-12` (budget `4.444e-09`) — **PASS**
  - `stiff_1e5_g1e8` (`κ=1e5, gap=1e-8`, `cond(I - dt/2·Ω_K) = 7.143e+04`): 1-step `2.842e-13`, 1,000-step `2.159e-11` (budget `1.586e-07`) — **PASS**
  - Source: `runs_v3/A4_gpu_ref/results.json` (`b6cf6a0107c4a3c522f316f266d23f9acd643e814c03ca9b8ffeeaba8227dd50`)
- **Compiled `sm_120` CUDA kernel (`csrc/fused_cayley_solve_d.cu`, `clutch/cuda_cayley_solve_d.py`, `make -C csrc`):** **PASS** (`SOLVE_BATCHED_PATH == "cuda"`, `tests/test_cayley_solve_batched.py` **T1–T9 all PASS**; full suite `18/18 PASS`; `clutch/` carries this repo's own kernel and wrapper and G8 records their hashes):
  - `unit_J` (`cond = 1.000e+00`): 1-step `4.441e-16`, 1,000-step `5.906e-14` (budget `2.220e-12`) — **PASS**
  - `stiff_1e3` (`cond = 2.630e+01`): 1-step `5.329e-15`, 1,000-step `1.194e-12` (budget `5.841e-11`) — **PASS**
  - `stiff_1e4` (`cond = 2.002e+03`): 1-step `3.553e-14`, 1,000-step `3.254e-12` (budget `4.444e-09`) — **PASS**
  - `stiff_1e5_g1e8` (`cond = 7.143e+04`): 1-step `1.705e-13`, 1,000-step `2.208e-11` (budget `1.586e-07`) — **PASS**
  - `T7` CUDA vs torch fallback (`stiff_1e5`): `1.421e-13` (`<= 1e-12`, **PASS**)
  - `T8` forced full row swap (`piv = [6..11, 0..5]`): `4.441e-16` (**PASS**)
  - Source: `runs_v3/A4_cuda_d/results.json` (`890acc710643326512b1903411994aa64753f4fd0a82837b2a8c35915f1ef8ac`)

---

## Generalization of `C` Across `λ` and `n` (`a5_c_generalize.py`)

Fixed `dt·√κ = 0.25`, `κ = 1e3`, `gap = 1e-6`, `T = 10.0`, 30 seeds per point (`runs_v3/A5_c_generalize/results.json`, `17b1fa4767d75b54f11cf013eddc62931476638fe512f56be706f2a5653ee6ae`):

- **`λ` sweep (fixed `n = 6`):** `λ = 0.0 → C = 0.1969 [0.1619, 0.2268]`, `λ = 0.1 → 0.1556 [0.0939, 0.2221]`, `λ = 1.0 → 0.1511 [0.1226, 0.1817]`, `λ = 10.0 → 0.1665 [0.1276, 0.2201]`. **No significant variation in `C` is detected across `λ` (all 95% CIs overlap), including pure harmonic `λ = 0`** — consistent with the amplitude being set primarily by harmonic stiffness splitting rather than the quartic term.
- **`n` sweep (fixed `λ = 1.0`):** `n = 4 → C = 0.2390 [0.1881, 0.2445]`, `n = 6 → 0.1511 [0.1226, 0.1817]`, `n = 8 → 0.1598 [0.1321, 0.1830]`, `n = 12 → 0.1449 [0.1061, 0.1732]`.
  - **Flagged quirk (`n = 2`):** `C = 0.0003 [0.0002, 0.0004]` because `build_K_stiff_gap(2, 1000, 1e-6)` pins the only two eigenvalues to `[1.0, 1.0 + 1e-6]`, overwriting the high eigenvalue so `κ ≈ 1` (not `1000`). Excluded from `C` comparison.

---

## Arm A6 — `n`-Body Regime Map (`a6_nbody.py`)

Closes the README / prior-art-matrix open item 8 scope gap: `n ∈ {2, 4, 8, 16}`, `λ ∈ {0.01, 0.1, 1.0, 10.0}`, `T = 10.0`, `dt = 0.01`, seeds `0–9` (`runs_v3/A6_nbody/results.json`, `683e69b789488eb581e044b88ec3607c57247299087c07d44380bff91f93075d`):

- **`16/16` cells PASS**, `160/160` positive controls (Verlet) passed, `160/160` negative controls (Euler) failed as expected.
- Clutch median energy error was below Verlet in all 16 cells, but the margin is strongly `λ`-dependent. Median clutch/Verlet ratio: `0.127–0.267` at `λ = 0.01`, `0.713–0.857` at `λ = 1.0`, `0.962–0.979` at `λ = 10.0`. The advantage is therefore large in the harmonic-stiffness-dominated regime, modest at `λ = 1`, and within the noise of 10 seeds at `λ = 10`. Raw per-seed arrays are now recorded in `a6_nbody.py` for direct paired testing.

---

## Long-Horizon A2 & Eigenvalue `-1` Pole Sweep (Prior-Art Matrix #5 & #9)

All **9 / 9** openings in `docs/prior-art-matrix.md` are now closed. A consolidated 47-row master ledger sits at `runs_v3/ledger.csv` (`e3d7b568e5fb262847ce0bfe5743d7b890756a77ca44bc42540bbe4760fc19f6`).

- **Opening #5 — Long-horizon A2 (`a2_long_horizon.py`, `dt = 0.05`, `λ = 1.0`):**
  - `T = 1,000` (`N = 20,000`, seeds `0–9`): `R = 0.968–1.062`, `norm_step = 5.17e-16–6.73e-16`, final Jacobian `||MᵀJM − J|| = 2.22e-16–3.33e-16`, strictly below Verlet on `10/10` seeds; Euler (200 steps) failed `10/10`.
  - Deep probe `T = 5,000` (`N = 100,000`, seed `0`): `clutch_E = 8.767e-04` (vs `8.609e-04` at `T = 1,000`), `R = 1.008`, `norm_step = 5.85e-16`; Verlet `1.255e-03`, `R = 0.977`.
  - Source: `runs_v3/A2_long_horizon/results.json` (`721e3c0a0253d049a903feeb4cdeab1ba4190e95c2855b19446944f9447f8e90`).
- **Opening #9 — Eigenvalue `-1` pole sweep on `Ω_K` (`a5_pole_sweep.py`, compiled `sm_120` CUDA kernel):**
  - Swept `dt·√κ ∈ [0.5, 200.0]` at `κ = 1e3, gap = 1e-6` and `κ = 1e5, gap = 1e-8`.
  - At the extreme corner (`κ = 1e5, dt·√κ = 200.0`), `min |eig + 1| = 1.9999e-02` and `cond(I − dt/2·Ω_K) = 9.999e+04`, yet the kernel holds `res_def = 1.82e-12`, `res_symp = 1.48e-12`, and 1-step parity `8.08e-12` (`< 1e-10`).
  - Source: `runs_v3/A5_pole_sweep/results.json` (`38902243a25c7be384f07ea36b734088486582211941def53e13d1e95792798a`).

---

## Hardening Battery (`run_hardening_battery.py`)

Source: `runs_v3/hardening/results.json` (`3dd565e34c1aa2864602b3cf13e54e978dae636a03e29d86380ffe2fa80cbd1c`):

- **1. Mutation battery (`6/6` caught):** `M1` transpose solve (`3.82e-02`), `M2` flipped `-dt` (`7.63e-02`), `M3` dropped pivot (`4.44e+14`), `M4` swapped halves (`4.02`), `M5` single-entry `1e-12` perturbation (`res = 1.00e-12`, `state = 3.82e-12`), `M6` float32 branch (`5.21e-05`). Note that `M5` (`1e-12`) sits below `A1`'s drift budget (`2.22e-10`), so it is caught by `G1_map` (`<= 1e-15`) and `G7_pos_res` (`<= 1e-12`), **not** by the drift gate alone.
- **2. Bit-exactness (CUDA `sm_120` vs CPU `float64` fallback):** Not bit-identical (reduction order / FMA): `unit_J` `92.2%` identical (`max_ulp = 1`, `max_abs = 4.44e-16`), `stiff_1e3` `49.9%` (`max_ulp = 189` at `|val| = 4.67e-3`, `|diff| = 1.64e-16`, `p99_ulp = 7`, `max_abs = 3.55e-15`), `stiff_1e4` `46.5%` (`max_ulp = 20` at `|val| = 0.341`, `|diff| = 1.11e-15`, `p99_ulp = 8`, `max_abs = 2.84e-14`), `stiff_1e5_g1e8` `29.3%` (`max_ulp = 705` at `|val| = 5.73e-4`, `|diff| = 7.64e-17`, `p99_ulp = 41`, `max_abs = 2.27e-13`). `median_ulp = 1` across all cases; `max_ulp` is non-monotonic solely because the worst-ULP entry lands on a small-magnitude cancellation element, while `p99_ulp` and `max_abs` grow monotonically.
- **3. Fresh seeds `10–19` (zero gate flips; combined 20-seed `0–19` spreads):** Every gate in `A1`–`A4` remains **PASS** on `runs_v3/fresh_seeds_10_19/{A1..A4}/results.json` (`A1`: `c951ca0b9a4a2514feecbaa06495ea52e4b5d9030bb8736fa09ab2fc8aef45c5`, `A2`: `62293d77a369cfcf54b790f050f0da266f646f0d4aa99768eee199e868bfa139`, `A3`: `eb9813e4cf688e118414c130fffa24921ace7e2313ae01a645e41519e2efc5f5`, `A4`: `fcc442213cf0531d415b746525122b40d628a65c6927dcca81488be3013f5860`):
  - `A1` (20 seeds): `G1_drift` `5.791e-12` to `5.867e-12` (`≤ 2.220e-10`), `G1_map` `5.551e-17` to `4.441e-16` (`≤ 1.0e-15`), Euler `G7_neg` `20/20`.
  - `A2` (20 seeds): `G2` two-half ratio `R` at `dt = 0.01` spans `0.872` to `1.236` (`0.722` to `1.236` across all 60 runs / 3 `dt`, gate `≤ 2.0`); `G3` order mean `2.047` (per-seed `2.000` to `2.170`; 10-seed block means `2.032` to `2.062`); Euler `G7_neg` `60/60`, skew control `60/60`.
  - `A3` (20 seeds): regularized clutch `max_rel_energy_err` `1.577e-03` to `1.473e-02` (matching Verlet `1.577e-03` to `1.473e-02`, `20/20` within `2×`), `dt×10` `G7_neg` `20/20`.
  - `A4` (20 seeds): `G5` `4.441e-16` (`≤ 1.0e-10`), `G7_pos` `0.0`, `G7_neg` `0.0711`, `G8` `PASS`.
- **4. Empirical `float32` vs worst-case bound (`κ = 1e5, gap = 1e-8`):** Measured `state_max_abs_err = 1.210e-04`, `row_rel_err_max = 1.752e-06` (`5.76` digits), `matrix_C_rel_err = 1.261e-07` — vs worst-case bound `cond × eps_f32 = 8.5e-3`.
- **5. Defective (non-diagonalizable Jordan-block) generator (positive result):** Because the Cayley transform is a rational function of `Ω`, it never needs an eigenbasis. On a defective generator with `cond(eigvecs) = 3.24e+33`, the CUDA kernel holds `res_def = 1.110e-16`, 1-step parity `8.882e-16`, and 100-step parity `4.441e-14`.
- **6. End-to-end dimension chain (`64 → 24 → 8 → 4`):** Per-stage joint norm drift `1.90e-16`, `3.06e-16`, `2.64e-16` (`grads_finite = True`); `NestedDimensionalClutchTower(4, 8, 24, 64)` `max_norm_drift = 1.776e-15` (**PASS**).

---

## Throughput Benchmark (`bench_cuda_throughput.py`)

Source: `runs_v3/bench_throughput/results.json` (`fb9178e013715c264b82589824d68bd39abd3d50b26a0d617e4d382c9f54d163`), RTX 5060 Ti (`sm_120`), `torch 2.15.0+cu132`, `float64`, `max_abs_diff <= 1.78e-15` vs CPU on every shape:

| `D` | `B` | Custom CUDA (ms) | PyTorch GPU LU (ms) | Speedup vs Torch GPU | CUDA `rows/s` | `max_diff` vs CPU |
|---:|---:|---:|---:|---:|---:|---:|
| `8` | `64` | `0.1275` | `0.1989` | `1.56×` | `5.02e+05` | `4.44e-16` |
| `8` | `1024` | `0.1337` | `0.1929` | `1.44×` | `7.66e+06` | `8.88e-16` |
| `12` | `1` | `0.1466` | `0.2815` | `1.92×` | `6.82e+03` | `4.44e-16` |
| `12` | `64` | `0.1108` | `0.1608` | `1.45×` | `5.78e+05` | `8.88e-16` |
| `12` | `1024` | `0.1461` | `0.2165` | `1.48×` | `7.01e+06` | `1.33e-15` |
| `12` | `16384` | `0.9186` | `0.3671` | `0.40×` | `1.78e+07` | `1.33e-15` |
| `24` | `64` | `0.2114` | `0.1997` | `0.94×` | `3.03e+05` | `1.33e-15` |
| `24` | `1024` | `0.3280` | `0.2921` | `0.89×` | `3.12e+06` | `1.78e-15` |
| `24` | `16384` | `2.3917` | `0.6856` | `0.29×` | `6.85e+06` | `1.78e-15` |

- **Amortized apply-only (`D = 12, B = 16384`):** `0.7188 ms` (`2.28e+07 rows/s`).
- **Takeaway:** The custom `sm_120` kernel beats PyTorch GPU LU at small/medium batches (`D ≤ 12, B ≤ 1024`: `1.44×–1.92×`, lower launch overhead), whereas PyTorch GPU LU beats the custom kernel at large batches and `D = 24` (`2.5×–3.5×` faster at `B = 16384`). CPU timing (`20–271 ms` at `B ≥ 64`) shows wide OpenBLAS thread-scheduling noise; at `B = 1, D = 12`, CPU (`0.0250 ms`) is `5.9×` faster than GPU due to launch overhead.

---

## Figures (`make_figures.py`)

- `figures/fig1_deconfound.svg` — Pass fraction vs `dt·√κ` at fixed `κ = 1e3` and `1e4` (`T = 10`, seeds `0–9`).
- `figures/fig2_t_exponent.svg` — `med_E(T)` vs `T` log-log with 95% bootstrap CIs, WLS `α = 0.0132 ± 0.0156`, and `T^0.5` reference.
- `figures/fig3_c_generalize.svg` — `C = med_E / (dt·√κ)²` across `λ` and `n`.

---

## Traceability Index

| Commit | Script / File | Purpose |
|---|---|---|
| `ce0d43e` | `harness.py`, `runs/` | Unmodified protocol v2 harness, tests, and runs (preserved control failures) |
| `5ae8cda` | `exetasis-peira-protocol-v3.txt` | Protocol v3 spec with explicit per-arm `N` bounds |
| `13f2e49` | `harness_v3.py`, `runs_v3/A1–A5/` | Protocol v3 harness and full arm runs |
| `d948656` | `a5_deconfound.py`, `runs_v3/A5_deconfound/` | Fixed-`T` `dt` sweep at `κ = 1e3` and `1e4` (seeds `0–9`) |
| `4b4e711` | `a5_bisect_df.py`, `runs_v3/A5_bisect_df/` | Fine `D → F` bisection confirming Stormer-Verlet limit `2.0` (`±0.0125`) |
| `6040715` | `a5_t_scaling.py`, `runs_v3/A5_t_scaling/` | Initial `T = 1, 10, 100` sweep (contains flagged clamped cell `T = 1, 1.80`) |
| `9bda5b4` | `a5_t_exponent.py`, `runs_v3/A5_t_exponent/` | 500-run geometric `T`-ladder (`α = 0.0132 ± 0.0156` rescaled, `≤ 0.044` 95%) |
