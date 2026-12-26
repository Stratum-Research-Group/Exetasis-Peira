# Research Round 91 — Response to Review Commit `453e41d`

- **Protocol:** `research_round91_review_453e41d`
- **Base commit:** `c3922236c6a3c2849ec3d7ca7db06fbbfb8163d9`
- **Module (patched):** [manifold_v2.py](../manifold_v2.py) (`sha256: dd771fc5f16f27e844b8524a85eb149d2709f65ef32da8ee378e4342e867f5e5`)
- **Unit tests:** [test_manifold_v1.py](../test_manifold_v1.py) + [test_manifold_v2.py](../test_manifold_v2.py) (`Ran 18 tests in 0.083s — OK`)
- **Script:** [research_round91.py](../research_round91.py) (`sha256: 75384cd3b6d4699b209d21cfa8a60935ddfba65e06f81699ba00622c6e99e666`)
- **Artifact:** [runs_v3/research_round91/results.json](../runs_v3/research_round91/results.json) (`sha256: b289e23e068c1ff627037347130b9c50d018c8a2ff9c0196159c2c8dae8f0a51`, verified via `MANIFEST.sha256`)
- **Runtime:** `10.74 s` (exit `0`)

---

## Fixes Applied to `manifold_v2.py` (All Covered by Regression Tests)
1. **Superseded stage cleared on rejection (`test_direct_reject_clears_older_stage`):**
   - Exact `453e41d` repro (`stage(0, 1, [1, 1]) → direct reject(0, 2) → save/reload`): `read(0)` returns **`[0.0, 0.0]`** (NOT `[0.2125, 0.2125]`), while preserving newer pending stages (`v3` survives an older `v2` rejection).
2. **Atomic batch validation (`test_publish_batch_atomic_failure_leaves_version_intact`):**
   - `ImmutableIndexStoreV2.publish_batch()` validates shapes, index bounds, and finiteness **before** acquiring state or incrementing `_version`.
3. **Input-dependent residual statistic (`input_dependent_T`):**
   - Added `T = ‖Xᵀe‖² / ‖e‖² − 1` (`e = R û`) with safe zero-residual guard (`zero_residual_T = 0.0`).

---

## Q1 — Reject Lifecycle & Save/Reload Stress (`100` Trials)
- `stale_leaks = 0`, `lost_newer = 0`.

---

## Q2 — Matched-Audit Permanent Write Damage (`40` Paired Streams, Same `90`-Check Cap)

| Policy | `served_mse` | `perm_mse` | `worst_5pct_dmg` | `useful / harmful` writes |
| :--- | ---: | ---: | ---: | ---: |
| **`no_write`** | **`0.2606`** | `0.6139` | **`0.0000`** | `0.00 / 0.00` |
| `current_write` | `0.2936` | **`0.6039`** | `0.2411` | `1.45 / 6.60` |
| `double_confirm_write` | `0.2946` | `0.6135` | **`0.0414`** | `0.12 / 0.55` |

- Paired 95% CI (`double − current`): `perm_mse = [+0.0012, +0.0182]`, **`worst_5pct_dmg = [-0.2229, -0.1744]` (`−82.8%`)**.
- **Honest verdict:** `double_confirm_write` cuts worst-5% fact damage **`5.8×`** and harmful writes **`12×`** (`6.60 → 0.55`), but does **not** beat `current_write` on `perm_mse`, and **`no_write` beats both write policies on served MSE** (`0.2606` vs `0.2936 / 0.2946`) when given the identical audit stream. Keep permanent autonomous writes gated.

---

## Q3 — Input-Dependent Residual Statistic `T = ‖Xᵀe‖²/‖e‖² − 1` (`400` Fresh Windows/Cell)

97.5th-percentile thresholds fitted on `600` separate genuine independent windows per input count (`zero_residual_T = 0.0`):

| Config (`K × m`, `ρ`) | `thr_97.5` | Genuine accepted (95% Wilson CI) | Wrong accepted (95% Wilson CI) |
| :--- | ---: | ---: | ---: |
| `64 × 8`, `ρ = 0.00` | `+0.398` | `394/400` (`98.50%`, `[96.8, 99.3]`) | `22/400` (`5.50%`, `[3.7, 8.2]`) |
| `64 × 8`, `ρ = 0.25` | `+0.398` | `394/400` (`98.50%`, `[96.8, 99.3]`) | `97/400` (`24.25%`, `[20.3, 28.7]`) |
| **`128 × 4`, `ρ = 0.25`** | `+0.360` | **`393/400` (`98.25%`, `[96.4, 99.1]`)** | **`0/400` (`0.00%`, `[0.0, 1.0]`)** |
| `256 × 2`, `ρ = 0.25` | `+0.389` | `387/400` (`96.75%`, `[94.5, 98.1]`) | **`0/400` (`0.00%`, `[0.0, 1.0]`)** |
| **`512 × 1`, `ρ = 0.00`** | `+0.379` | **`389/400` (`97.25%`, `[95.1, 98.5]`)** | **`0/400` (`0.00%`, `[0.0, 1.0]`)** |

**Breakthrough:** Both **`128 × 4 (ρ = 0.25)`** and **`512 × 1 (ρ = 0.00)`** simultaneously clear the reviewer's strict Wilson bounds (**`> 95%` genuine lower bound AND `< 5%` wrong upper bound**), including under correlated noise!

---

## Q4 — Concurrent Publication Under Failed Batches & Racing Writers
- `failed_batches_caught = 5/5` (all injected `NaN` batches rejected without incrementing version)
- `v_after_20_pub = 20`, `v_after_racing_writers = 36` (`20 + 2 × 8` serialized cleanly)
- Long-lived `v0` reader snapshot: **`mismatches = 0`**, **`writer_errors = 0`**.
