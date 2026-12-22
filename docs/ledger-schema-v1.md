# Invariant-Keyed Ledger Schema (`v1`)

**Purpose:** Move from an arm-keyed lab notebook (`runs_v3/ledger.csv`, preserved read-only) to a **reference table keyed by the generator's mathematical invariants** (`runs_v3/ledger_invariants.csv`), so any future measurement from an arbitrary generator joins directly to the historical v3 baseline.

## Column Groups

### 1. Mathematical Invariant Key (Primary)
| Column | Type | Definition |
|---|---|---|
| `invariant_key_sha256` | hex64 / null | **Primary key:** SHA-256 over the canonical JSON serialization of the 15-field invariant tuple below (`sort_keys=True`, nulls preserved). Empty for `sweep_range` and `not_applicable_meta` rows so aggregates never collide with single-generator rows. |
| `generator_id` | string | Human-readable label only (not a key; renaming cannot orphan a row). |
| `dim` | int / null | Ambient phase-space dimension `D = 2n` (empty for multi-dim sweeps/meta). |
| `symmetry_class` | enum | `skew_symplectic`, `skew_non_hamiltonian`, `hamiltonian_non_normal`, `defective_jordan`, `tower_composition`, `meta_integrity`. |
| `spectrum_class` | enum | `pure_imaginary`, `repeated_defective`, `mixed_real_imag`, `complex_general`, `multi_sweep`, `n/a`. |
| `kappa` | float / null | Stiffness ratio `λ_max(K) / λ_min(K)` (empty for sweeps / non-applicable). |
| `gap` | float / null | Smallest positive eigenvalue separation of `K` (empty for sweeps / non-applicable). |
| `lam_quartic` | float / null | Quartic coupling `λ` (empty for sweeps / non-applicable). |
| `cond_omega` | float / null | `cond(Omega)` in 2-norm (computed on the actual varying operator, never fixed `J`). |
| `cond_lhs` | float / null | `cond(I − dt/2·Omega)` in 2-norm (computed on the actual varying operator). |
| `cond_eigvecs` | float / null | `cond(V)` from `np.linalg.eig(Omega)` (`> 1e6` flags defectiveness). |
| `is_defective` | bool / null | `true` if `cond_eigvecs > 1e6`, `false` otherwise, empty for meta/sweep rows. |
| `min_dist_to_minus_one` | float / null | `min |eig(Cayley(Omega, dt)) + 1|` (pole proximity, Helfrich et al. 2017). |
| `dt` | float / null | Step size `dt` (empty for multi-`dt` runs; see `sweep_spec`). |
| `steps_N` | int / null | Step count `N` (empty for multi-`N` runs; see `sweep_spec`). |
| `dt_sqrt_kappa` | float / null | Dimensionless stiffness `dt·√κ` (empty when `kappa` or `dt` is null). |
| `physical_T` | float / null | Physical integration interval `dt · N` (empty for multi-`T` runs). |
| `sweep_spec` | string | Free-text description of ranges for `sweep_range` or multi-`dt`/`N` rows; empty for exact single-point rows. |

### 2. Gate & Measurement
`gate`, `control`, `outcome`, `metric`, `value`, `threshold`

### 3. Provenance (Secondary — Kept Beside the Key)
`arm`, `seed_set`, `artifact`, `artifact_sha256`, `script_sha256`, `provenance_sha256`, `source_commit`, `commit`, `command`, `settings_sha256`, `invariants_source`, `is_current`, `supersedes_artifact_sha256`, `numpy_blas`

### `invariants_source` Values
- `recomputed_from_generator` — `cond_omega`, `cond_lhs`, `cond_eigvecs`, `is_defective`, and `min_dist_to_minus_one` computed directly from the reconstructed generator matrix `Omega` and `dt`; `invariant_key_sha256` populated.
- `sweep_range` — row summarizes a multi-generator or multi-step sweep (`sweep_spec` populated; varying numeric key columns and `invariant_key_sha256` left null).
- `not_applicable_meta` — integrity/provenance (`G8`) or multi-stage architectural check (`dimension_tower_64_to_4`) without a single matrix generator.

## Guarantees
- **Basis dependence of `invariant_key_sha256`:** `cond_omega`, `cond_lhs`, and `cond_eigvecs` in the 2-norm are *not* similarity-invariant (`S Ω S⁻¹` changes all three and therefore changes `invariant_key_sha256`). The key intentionally identifies a **concrete matrix representation in its given basis** — the object whose floating-point solve is actually tested — not an abstract similarity class.
- **Row identity (unique constraint):** `(invariant_key_sha256, gate, control, seed_set, commit, threshold)` is unique across all keyed rows (enforced on both backfill and CLI append).
- **Superseding policy (no silent double-counting):** Historical rows are never deleted. When multiple rows share `(invariant_key_sha256, gate, control, seed_set)`, only the latest row has `is_current = true` (with `supersedes_artifact_sha256` pointing to the prior row's `artifact_sha256`), and earlier rows have `is_current = false`. Exact-identity re-appends are deduplicated idempotently. Downstream aggregates filter on `is_current = true`.
- `runs_v3/ledger.csv` and `runs_v3/ledger_invariants.csv` are **protected** from CLI `--append-ledger`.
- Every numeric key column parses strictly as `float`/`int` or empty null (enforced at write time).
- Row count in `runs_v3/ledger_invariants.csv` equals `runs_v3/ledger.csv` (47 data rows + header).
- All future instrument runs (Stage 2 & Stage 3) write directly in this schema.
