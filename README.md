<p align="center">
  <img src="assets/exetasis_peira_logo.jpg" alt="Exetasis Peira — Stratum Research Group" width="700" />
</p>

# Exetasis Peira

**Structure-Preservation Validation Harness, Arbitrary-Generator Cayley Instrument & 3D/4D/6D Viewers for the Symplectic Cayley Clutch**  
*Developed and maintained by **Stratum Research Group**.*

[![Python](https://img.shields.io/badge/Python-3.10%2B%20%7C%20NumPy-3776AB.svg)](exetasis_cli.py)
[![CUDA](https://img.shields.io/badge/CUDA-sm__120%20%7C%20float64%20LU-76B900.svg)](csrc/)
[![Protocol v3](https://img.shields.io/badge/Protocol%20v3-A1--A6%20%7C%2047%2F47%20Tests%20PASS-brightgreen.svg)](RESULTS.md)
[![Provenance](https://img.shields.io/badge/Ledger-SHA--256%20Hash--Locked-success.svg)](docs/ledger-schema-v1.md)
[![Organization](https://img.shields.io/badge/Owner-Stratum%20Research%20Group-black.svg)](https://github.com/Stratum-Research-Group/Exetasis-Peira)

`symplectic-integrators` · `cayley-transform` · `structure-preservation` · `hamiltonian-dynamics` · `numerical-analysis` · `cuda-float64` · `scientific-computing` · `reproducible-research`

A scheme that claims to preserve structure has to be tested against that claim, not against a reference trajectory. Trajectory matching cannot separate a correct integrator from a wrong one that happens to shadow the truth for a while, and it cannot tell a stepping artefact from a defect in the construction. This repository tests invariants, scaling, and arithmetic directly, preserves its own control failures (`runs/` at `ce0d43e`), and records enough provenance that any number it produces can be traced back to its exact script, commit, and SHA-256 artifact hash.

> **Quick links:**
> [RESULTS.md](RESULTS.md) ·
> [docs/paper.md](docs/paper.md) ·
> [docs/prior-art-matrix.md](docs/prior-art-matrix.md) ·
> [docs/ledger-schema-v1.md](docs/ledger-schema-v1.md) ·
> [docs/viewer-encoding.md](docs/viewer-encoding.md)

---

## Verified Summary (`main` @ `474c522`)

### Findings
- **Usability boundary & constant:** In the stiff harmonic-coupled regime (`κ = 1e3`, `gap = 1e-6`, `g = 0.05`), the `P/D` boundary at `dt·√κ = 0.52` is a stationary `50/50` contour over two decades of physical time (`T ∈ [1, 100]`, 500 disjoint seeds). The measured coefficient is **`C ≈ 0.180`** (`0.1664–0.1903`; sample mean `0.1801 ± 0.0089` across five independent `T` points; `runs_v3/A5_t_exponent/results.json`).
- **Time-invariance:** WLS log-log fit yields secular exponent **`α = 0.0132 ± 0.0156`** (rescaled by `√(χ²/dof) = 0.752`, 95% CI `[-0.0174, +0.0439]`, i.e., `α ≤ 0.044`), ruling out `med_E ∝ √T` (`α = 0.5`) at `23.4σ` against the unscaled bootstrap SE `0.0208` (`31.2σ` rescaled).
- **Off-contour 4-ensemble check (`120` seeds):** Across four independent 30-seed ensembles (`dt·√κ ∈ {0.15..0.65}`, `g ∈ {0.01, 0.02, 0.05}`), `C` is flat within each ensemble (`CV = 1.0%–1.9%`). The 500-seed `C = 0.1801` predicts **`9/12`** brackets overall (`+1.10%` to `+15.53%`; the 3 misses are `ens1`, whose `C` landed at `0.837×` prior; `runs_v3/A5_off_contour_4ens/results.json`).
- **Conditioning deconfounded:** Fixed-`κ` `dt` sweep at constant `T = 10.0` (`κ = 1e3` vs `1e4`) flips `P → D` (`0.351 → 0.534`) and `D → F` (`1.874 → 2.848`) at identical grid steps (`z = 1.55, p = 0.12`), bounding any effect of a `6.3×–10.0×` jump in `cond(I − dt/2·Ω_K)` below one grid step (`runs_v3/A5_deconfound/results.json`).
- **Eigenbasis-free defective stability:** Because the Cayley step is a rational function of `Ω`, it requires no diagonalization. On a defective Jordan-block generator (`cond(eigvecs) ~ 3.24e+33`), the `sm_120` CUDA kernel holds residual `1.110e-16` and 100-step parity `4.441e-14` (`runs_v3/hardening/results.json`).
- **Empirical `float32` vs worst-case bound (`κ = 1e5, gap = 1e-8`):** Measured `state_max_abs_err = 1.210e-04` (`row_rel_err_max = 1.752e-06`, `~5.76` digits) — still six orders above `A4`'s `1e-10` gate — vs the adversarial worst-case bound `cond × eps_f32 = 8.5e-3`.

### Validation (Reproduced Known Results & Certification)
- **Protocol v3 arms `A1`–`A4` (20 seeds `0–19`, zero gate flips):** All gates **PASS**.
- **Störmer-Verlet limit (`a5_bisect_df.py`):** `D → F` reproduces `dt·√κ ∈ [1.975, 2.000]` (`±0.0125`).
- **`A4` / `G5` CUDA parity (`csrc/fused_cayley_solve_d.cu`):** **PASS** at `4.441e-16` (`unit_J`) through `2.208e-11` (`stiff_1e5_g1e8`, 1,000 steps; `T1–T9` + `18/18` PASS).
- **Long-horizon `A2` (`T = 5,000`, `N = 100,000`):** `R = 1.008`, `norm_step = 5.85e-16`.
- **`-1` pole sweep (`dt·√κ = 200.0`, `κ = 1e5`):** `d(-1) = 1.9999e-02`, parity `8.08e-12`.
- **`A6` `n`-body map:** `16/16` cells pass across `n ∈ {2,4,8,16}`, `λ ∈ {0.01,0.1,1,10}`.
- **Mutation battery:** `6/6` injected faults caught (`M5` `1e-12` caught by `G1_map`/`G7_pos_res`, not `G1_drift`).
- **Dimension chain (`64 → 24 → 8 → 4`):** `NestedDimensionalClutchTower` `max_norm_drift = 1.776e-15`.
- **CUDA `float64` throughput (RTX 5060 Ti `sm_120`):** Custom kernel wins at `D ≤ 12, B ≤ 1024` (`1.44×–1.92×` vs PyTorch GPU LU); PyTorch GPU LU wins at `B = 16384` (`2.5×–3.5×` faster). Amortized apply-only (`D=12, B=16384`): `0.7188 ms` (`2.28e+07 rows/s`).
- **Prior-art matrix:** **9 / 9** openings closed (`docs/prior-art-matrix.md`).

---

## Repository Layout

| Path | Role |
|---|---|
| `clutch/`, `csrc/` | First-party Symplectic Cayley Clutch (Python, Triton, CUDA `sm_120` `float64` LU kernel). Hashes tracked in `clutch/PROVENANCE.json`. |
| `harness.py`, `runs/`, `exetasis-peira-protocol-v2.txt` | Unmodified Protocol v2 harness and runs (preserved at `ce0d43e` as control-failure evidence). |
| `harness_v3.py`, `runs_v3/A1–A5/`, `exetasis-peira-protocol-v3.txt` | Protocol v3 harness and verified arm artifacts (plus `runs_v3/fresh_seeds_10_19/`). |
| `a5_deconfound.py`, `a5_bisect_df.py`, `a5_t_scaling.py`, `a5_t_exponent.py` | Deconfounding, `D→F` bisection, `T`-scaling, and 500-seed `T`-exponent studies. |
| `a5_c_generalize.py`, `a5_off_contour_grid.py`, `a5_off_contour_holdout.py`, `a5_off_contour_4ens.py` | `C` generalization across `λ`/`n` and 4-ensemble (`120`-seed) out-of-sample contour checks. |
| `a2_long_horizon.py`, `a5_pole_sweep.py`, `a6_nbody.py` | Long-horizon `A2`, `-1` pole proximity sweep, and `n`-body regime map. |
| `run_a4_parity.py`, `cuda_cayley_ref.py`, `run_hardening_battery.py`, `bench_cuda_throughput.py` | Reference GPU parity, 6-item hardening battery, and `float64` throughput benchmark. |
| `build_invariant_ledger.py`, `runs_v3/ledger.csv`, `runs_v3/ledger_invariants.csv` | Historical arm-keyed notebook (read-only, 47 rows) + invariant-keyed sidecar (`47` rows, `44` current, `3` superseded, torch-free backfill, `numpy_blas` provenance). |
| `generator_probe.py`, `exetasis_cli.py` | Arbitrary-generator probe and thin CLI instrument (pure numpy by default; optional CUDA parity). |
| `make_figures.py`, `exetasis_view.py`, `figures/` | Publication SVGs (`fig1–3`) and static 3D/4D/6D point-cloud SVG viewers (`view_*`) + JSON sidecars. |
| `tests/` | Torch-free suites (`test_generator_probe.py`, `test_exetasis_cli.py`, `test_exetasis_view.py`) and torch/CUDA suites (`test_harness.py`, `test_cayley_solve_batched.py`). |
| `assets/`, `scripts/build_logos.py` | Stratum Research Group visual identity mark (`assets/exetasis_peira_logo.jpg`) and 4x-supersampled concept logo generator. |
| `docs/` | `paper.md`, `prior-art-matrix.md`, `ledger-schema-v1.md`, `viewer-encoding.md`. |

---

## What Is Being Tested

The clutch applies a Cayley step

    Cay(S) = (I - S/2)^-1 (I + S/2)

For a quadratic Hamiltonian with a skew generator, the Cayley transform is exact. That case is a harness check (`A1`), not evidence. The substantive questions are nonlinear long-time behavior (`A2`), stiffness and near-degeneracy (`A3`, `A5`, `A6`), `float64` CUDA kernel parity (`A4`), and arbitrary user-supplied generators (indefinite, defective, complex, non-skew).

### Validation Arms & Gates

| Gate | Arm | Pass condition |
|---|---|---|
| `G1_drift` / `G1_map` | **A1** (linear) | Rounding drift `<= 10·N·eps` (`2.220e-10` at `N = 10⁵`) and single-step map error `<= 1e-15` |
| `G2` | **A2** (nonlinear quartic) | Two-half energy-error ratio `R <= 2.0` |
| `G3` | **A2** | Halving `dt` reduces error by `~4×` (conditioned on `is_palindromic = True`) |
| `G4` | **A3** (stiff `κ=1e5`) | Regularized clutch matches regularized Verlet within `2×`; unregularized diverges |
| `G5` | **A4** (GPU parity) | Compiled `sm_120` `float64` kernel matches numpy reference (`<= 1e-10`) |
| `G6` | **A5** (boundary map) | Complete grid over stiffness/separation with artifact hashes |
| `G7` | all | Every positive control passes and every negative control fails |
| `G8` | all | `clutch/` and `csrc/` match SHA-256 hashes in `clutch/PROVENANCE.json` |

Every arm runs explicit positive and negative controls; a gate that cannot be evaluated is recorded as `INCONCLUSIVE`, never as `PASS`.

---

## Arbitrary-Generator Instrument CLI (`exetasis_cli.py`)

Pure numpy by default (runs with no `torch` installed); enables `sm_120` `float64` CUDA parity automatically when `torch` + CUDA + `build/libfused_cayley_solve_d.so` are available (disable with `--no-cuda`).

```bash
# Built-in generators: J_so12, indefinite_hamiltonian_d12, defective_jordan_d12,
#                      complex_skew_hermitian_d12, non_skew_d12
python3 exetasis_cli.py --builtin defective_jordan_d12 --dt-logspace 1e-3,1e4,8 --no-cuda

# Custom matrix (.npy, .npz, .csv, or .txt) with JSON report and ledger append
python3 exetasis_cli.py --matrix my_omega.npy --dt-sweep 1e-3,1e-2,1e-1 \
  --cond-warn 1e12 --json-out out/report.json --append-ledger out/ledger.csv
```

Gates reported per step: `G_def` (scaled by `max(1, ||dt·Ω||/2)`), `G_sym`, `G_orth`, `G_symp` (`NOT_APPLICABLE` when preconditions do not hold), `G_pole_guard` (`d(-1) >= 1e-3`), `G_cond_guard` (`cond_lhs < --cond-warn`, default `1e12`), `G_neg_flipped_dt`, and `G_cuda_parity`.

Write-path guarantees:
- Captures `commit` via `git -C <REPO_ROOT> rev-parse HEAD` regardless of cwd.
- Persists an on-disk JSON artifact (`--json-out` or `<ledger_dir>/artifacts/<id>_<sha12>.json`) with `artifact_sha256`, `script_sha256`, `provenance_sha256`, `settings_sha256`, `command`, `threshold`, and `numpy_blas`.
- Deduplicates exact `(invariant_key_sha256, gate, control, seed_set, commit, threshold)` identities idempotently; marks prior rows `is_current=false` with `supersedes_artifact_sha256` on new commits/thresholds.
- Refuses to modify `runs_v3/ledger.csv` or `runs_v3/ledger_invariants.csv`.

---

## Static 3D / 4D / 6D Viewers (`exetasis_view.py`)

Pure-numpy hand-written SVG point-cloud views with JSON sidecars (see [docs/viewer-encoding.md](docs/viewer-encoding.md)):

```bash
python3 exetasis_view.py --source boundary --views 3d,4d,6d
python3 exetasis_view.py --source pole --views 3d,4d,6d
python3 exetasis_view.py --source demo --views 3d,4d,6d
```

- Per-axis scaling (`--scale auto|log|linear`, default `auto`): `log10` iff strictly positive, else linear; `--scale log` refuses non-positive axes by name.
- Constant non-positional channels are named in the caption rather than drawn (`exit 0`); missing/constant positional axes or `< 3` varying axes exit `1`.
- Verified retained pairwise distances (`figures/view_*_{3d,4d,6d}.{svg,json}`):

| Source | `3d` `r` (ratio) | `4d` `r` (ratio) | `6d` `r` (ratio) |
|---|---:|---:|---:|
| `boundary` (`k=100`, 6th constant `1.99998`) | `0.885` (`0.79`) | `0.986` (`0.91`) | `1.000` (`1.00`) |
| `pole` (`k=24`, all 6 live) | `0.971` (`0.70`) | `0.986` (`0.81`) | `1.000` (`1.00`) |
| `demo` (`k=850`, seed `0`, linear) | `0.835` (`0.69`) | `0.895` (`0.80`) | `1.000` (`1.00`) |

---

## Running Tests & Building the CUDA Kernel

```bash
# Pure-numpy torch-free suites (29/29 PASS)
PYTHONPATH=. python3 tests/test_generator_probe.py
PYTHONPATH=. python3 tests/test_exetasis_cli.py
PYTHONPATH=. python3 tests/test_exetasis_view.py

# Torch-free historical ledger backfill (rebuilds runs_v3/ledger_invariants.csv read-only)
PYTHONPATH=. python3 build_invariant_ledger.py

# CUDA sm_120 float64 kernel build + full torch/CUDA tests (18/18 PASS)
make -C csrc
PYTHONPATH=. python3 tests/test_harness.py
PYTHONPATH=. python3 tests/test_cayley_solve_batched.py
```

---

## Provenance & Scope

- **First-party code:** `clutch/` and `csrc/` were forked from `Stratum-Research-Group/imf@334d889a0d06ef8182ac00628080c94ebd721865` and are maintained directly in this repository (`clutch/PROVENANCE.json`). Nothing is merged back into or imported from `imf`.
- **Preserved baselines:** `runs/` (v2), `runs_v3/A4/` (historical `BLOCKED`), and `runs_v3/ledger.csv` (47-row v3 notebook) are kept untouched.
- **What this does not establish:** This repository certifies numerical properties, failure boundaries, and arithmetic parity of the integrator. It makes no claim that the clutch is a good model of any downstream physical or ML task.
