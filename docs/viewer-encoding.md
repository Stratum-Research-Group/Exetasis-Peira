# Viewer Encoding (`exetasis_view.py`)

Pure-numpy static SVG point-cloud viewers (`3d`, `4d`, `6d`) reusing `make_figures._svg_header` (`.title-lg` 44 px bold, `.subtitle-lg` 22 px).

## Channel Map
| View | Position (3 axes) | Colour | Size | Opacity |
|---|---|---|---|---|
| `3d` | axes `0, 1, 2` | fixed `#2563eb` | `4.0 px` | `0.9` |
| `4d` | axes `0, 1, 2` | axis `3` | `4.0 px` | `0.9` |
| `6d` | axes `0, 1, 2` | axis `3` | axis `4` | axis `5` |

- **Declared channel resolutions** (`CHANNEL_LEVELS` — perceptual figures from the reference images, not measured here): `colour: 8`, `size: 4`, `opacity: 3`.
- **Per-axis scaling (`--scale auto|log|linear`, default `auto`):** `log10` iff every value in the axis is strictly positive, else linear; `--scale log` refuses any axis with `<= 0` by name.
- **Standardisation:** `z = (t − mean) / sd` with `ddof = 0`. Constant axes (`sd == 0`) are dropped from geometry and named in the caption/sidecar rather than drawn.
- **Channel ramp `u ∈ [0, 1]`:** rank-based `rank(z) / (k − 1)` with ties averaged. Colour is piecewise linear in sRGB `#dc2626 → #f1f5f9 → #2563eb`; 6D size `2.5 + 3.5u` px; 6D opacity `0.15 + 0.80u`.
- **Projection:** Orthographic, azimuth `30°`, elevation `20°`, `90 px` per unit `sd`, drawn far-to-near.
- **Retained distance:** `r` is the Pearson correlation between Euclidean distance over all surviving standardised axes (`true`) and over the axes drawn by the view (`shown`) across all `k(k−1)/2` pairs. `ratio = mean(shown) / mean(true)`. For `6d` with all declared axes varying, `r = 1.000` by construction.

## Axis Order per Source
- `boundary` (default): `kappa, gap, cond_K, med_clutch_err, med_verlet_err, min_dist_to_minus_one` (note: `min_dist_to_minus_one` is constant at `1.99998` across all 100 cells, so the 6th channel is left empty and captioned).
- `pole`: `kappa, gap, dt_sqrt_kappa, dt, min_dist_to_minus_one, cond_I_minus_dt2_Omega_K` (all 6 vary).
- `nbody`: `n, lam, median_clutch_energy_max_rel, median_verlet_energy_max_rel` (4 vary).
- `report`: `dt, cond_omega, cond_lhs, cond_eigvecs, min_dist_to_minus_one, spectral_radius_C`.
- `demo`: `x0..x5` (seed `0`, `850` points, `5` clusters, linear scaling).
- `matrix`: `col0..colN-1` unless `--axes` specifies names.
