# Invariant-Keyed Ledger Schema (`v1`)

**Purpose:** Move from an arm-keyed lab notebook (`runs_v3/ledger.csv`, preserved read-only) to a **reference table keyed by the generator's mathematical invariants** (`runs_v3/ledger_invariants.csv`), so any future measurement from an arbitrary generator joins directly to the historical v3 baseline.

## Column Groups

### 1. Mathematical Invariant Key (Primary)
| Column | Type | Definition |
|---|---|---|
| `generator_id` | string | Canonical identifier of generator class and parameters (e.g. `J_so12`, `OmegaK_d12_k1e5_g1e6`, `defective_jordan_d12`). |
| `dim` | int / string | Ambient phase-space dimension `D = 2n` (or `multi` for dimension sweeps). |
| `symmetry_class` | enum | `skew_symplectic`, `skew_non_hamiltonian`, `hamiltonian_non_normal`, `defective_jordan`, `tower_composition`, `meta_integrity`. |
| `spectrum_class` | enum | `pure_imaginary`, `repeated_defective`, `mixed_real_imag`, `complex_general`, `multi_sweep`, `n/a`. |
| `kappa` | float / string | Stiffness ratio `λ_max(K) / λ_min(K)` (or range / `n/a`). |
| `gap` | float / string | Smallest positive eigenvalue separation of `K` (or range / `n/a`). |
| `lam_quartic` | float / string | Quartic coupling `λ` (`0.0` linear, `1.0` standard nonlinear, range for sweeps). |
| `cond_omega` | float / string | `cond(Omega)` in 2-norm (computed on the actual varying operator, never fixed `J`). |
| `cond_lhs` | float / string | `cond(I − dt/2·Omega)` in 2-norm (computed on the actual varying operator). |
| `cond_eigvecs` | float / string | `cond(V)` from `np.linalg.eig(Omega)` (`> 1e6` flags defectiveness). |
| `is_defective` | bool / string | `true` if `cond_eigvecs > 1e6`, `false` otherwise, `n/a` for meta/multi rows. |
| `min_dist_to_minus_one` | float / string | `min |eig(Cayley(Omega, dt)) + 1|` (pole proximity, Helfrich et al. 2017). |
| `dt` | float / string | Step size `dt` (or list/range for multi-`dt` runs). |
| `steps_N` | int / string | Step count `N` (or range). |
| `dt_sqrt_kappa` | float / string | Dimensionless stiffness `dt·√κ`. |
| `physical_T` | float / string | Physical integration interval `dt · N`. |

### 2. Gate & Measurement
`gate`, `control`, `outcome`, `metric`, `value`

### 3. Provenance (Secondary — Kept Beside the Key)
`arm`, `seed_set`, `artifact`, `artifact_sha256`, `script_sha256`, `provenance_sha256`, `source_commit`, `commit`, `command`, `settings_sha256`, `invariants_source`

### `invariants_source` Values
- `recomputed_from_generator` — `cond_omega`, `cond_lhs`, `cond_eigvecs`, `is_defective`, and `min_dist_to_minus_one` computed directly from the reconstructed generator matrix `Omega` and `dt`.
- `sweep_range` — row summarizes a multi-generator or multi-step sweep (`kappa`, `gap`, `dt`, or `dim` varies across cells).
- `not_applicable_meta` — integrity/provenance (`G8`) or multi-stage architectural check (`dimension_tower_64_to_4`) without a single matrix generator.

## Invariants
- `runs_v3/ledger.csv` is **never modified** by `build_invariant_ledger.py`.
- Row count in `runs_v3/ledger_invariants.csv` equals `runs_v3/ledger.csv` (47 data rows + header).
- All future instrument runs (Stage 2 & Stage 3) write directly in this schema.
