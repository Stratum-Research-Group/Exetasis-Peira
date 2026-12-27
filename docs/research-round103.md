# Research Round 103 — Addressing Review Commit `288e3f1`

- **Baseline commit:** `791e6bd4b1cb73d420664c0b66e1630173d0248f`
- **Review addressed:** `imf-engineering-review-temp` @ `288e3f19195218f40f865c4da6f33d2c1ba981c0`
- **Script:** `research_round103.py`
- **Artifact:** `runs_v3/research_round103/results.json` (`SHA-256: 9f817ccff04b83a2ef125120c2225b3c18d7a1dc5e8a3b3a7d83a2c91994bcfe`, verified against `runs_v3/research_round103/MANIFEST.sha256`)
- **Runtime:** `72.64 s` (`exit 0`)
- **Unit tests:** `35/35 OK` (`test_manifold_v1.py` + `test_manifold_v2.py` in `0.266 s`)

## Code Changes (`manifold_v2.py`)

Added `verify_write_with_coverage(x, m, delta, X_v, Y_v, t_margin=1.745884, mode="directional", max_unobserved_frac=1e-3, rcond=1e-10)`:
- Validates finiteness and nonzero `||x||`.
- Checks identifiability via `||x^T - h X_v|| / ||x|| <= max_unobserved_frac` where `h = x^T X_v^+`, abstaining with `"insufficient_coverage"` on unidentifiable directions while allowing estimable directions in the same rank-deficient design.
- Checks residual degrees of freedom `nu = n - rank(X_v) > 0`.
- Supports both `mode="directional"` (`SE = 2 ||h|| ||E δ|| / √ν`) and `mode="scalar"` (`SE = 2 ||h|| ||E||_F ||δ|| / √(ν d_out)`).

## Results

### Q1 — Coverage-Checked Identifiability (`d ∈ {16, 32, 64, 128}`)
- **`100/100`** unidentifiable targets abstained (`insufficient_coverage`) and **`100/100`** estimable targets in the same rank-deficient design allowed across every dimension `d ∈ {16, 32, 64, 128}`.

### Q2 — Directional vs Scalar Gain Uncertainty (`40` Fresh Streams, `32/32` Split)

| Noise structure | Method | Harmful | Cumulative damage | Useful | Skipped useful |
| --- | --- | ---: | ---: | ---: | ---: |
| `isotropic` | `unconditional` | `1,050` | `0.16876` | `5,350` | `0` |
| `isotropic` | `scalar_1645` | `29` | `0.00533` | `4,285` | `508` |
| `isotropic` | **`scalar_1746`** | **`19`** | **`0.00358`** | `4,270` | `517` |
| `isotropic` | `directional_1746` | `30` | `0.00583` | `4,268` | `527` |
| `aniso_axis_80pct` | `unconditional` | `1,049` | `0.32980` | `5,351` | `0` |
| `aniso_axis_80pct` | `scalar_1645` | `254` | `0.06957` | `4,418` | `627` |
| `aniso_axis_80pct` | `scalar_1746` | `245` | `0.06557` | `4,385` | `652` |
| `aniso_axis_80pct` | **`directional_1746`** | **`60`** | **`0.01285`** | `4,105` | `713` |
| `aniso_rotated_80pct` | `unconditional` | `1,057` | `0.33428` | `5,343` | `0` |
| `aniso_rotated_80pct` | `scalar_1645` | `254` | `0.07040` | `4,415` | `625` |
| `aniso_rotated_80pct` | `scalar_1746` | `245` | `0.06612` | `4,383` | `647` |
| `aniso_rotated_80pct` | **`directional_1746`** | **`60`** | **`0.01384`** | `4,093` | `720` |

**Takeaway:** Under both axis-aligned and randomly rotated 80%-concentrated anisotropic noise, `directional_1746` cuts harmful writes by **`75.5%`** (`245 → 60`) and cumulative damage by **`79.1–80.4%`** (`0.06557 → 0.01285`, `0.06612 → 0.01384`) relative to matched `scalar_1746`. Under isotropic noise, `scalar_1746` remains tighter (`19` vs `30` harmful).

### Q3 — Equal-Cost `40`-Row Fresh-Candidate Retrieval (`ImmutableIndexStoreV2` + Midstream Restart)

| Arm | Mean MSE | Mean rank | Useful / Harmful | Max restart diff |
| --- | ---: | ---: | ---: | ---: |
| `cur40_uncond` | `0.1526` | `1.27` | `1,996 / 404` | `0.000000` |
| `cur20_uncond` | `0.1545` | `1.27` | `2,004 / 396` | `0.000000` |
| **`cur20_ver20_dir`** | **`0.1523`** | **`1.26`** | **`1,664 / 14`** | **`0.000000`** |

### Q4 — Midstream Reliability Reversal During Delayed Audits (`t=750`, `delay=100`)

| Policy | Hot MSE | Rare MSE |
| --- | ---: | ---: |
| **`global`** | **`0.2652`** | **`0.2657`** |
| `count_weighted` | `0.2783` | `0.2679` |
| `pooled_50` | `0.2816` | `0.2882` |
| `adaptive_pred_time` | `0.2850` | `0.2889` |
| `local` | `0.3156` | `0.3323` |

## Regression Test Added (`test_manifold_v2.py`)

- `test_verify_write_with_coverage_missing_direction`
