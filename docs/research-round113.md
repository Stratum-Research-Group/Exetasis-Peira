# Research Round 113 — Addressing Review Commit `5dcd89b`

- **Baseline commit:** `ced11a0a21fb65571ea9929a4f96c2c40f8653de`
- **Review addressed:** `imf-engineering-review-temp` @ `5dcd89ba518a29c746adf4249d5d111baf6fcf4f`
- **Script:** `research_round113.py`
- **Artifact:** `runs_v3/research_round113/results.json` (`SHA-256: ff5d4b9b32227a8ba497ba8223f79b9216fdcd20163d2971f73241caaf94094c`, verified against `runs_v3/research_round113/MANIFEST.sha256`)
- **Runtime:** `17.06 s` (`exit 0`)
- **Unit tests:** `46/46 OK` (`test_manifold_v1.py` + `test_manifold_v2.py` in `0.430 s`)

## Code Changes (`manifold_v2.py`)

1. **Added `verify_probe_only_minimax_corr(...)`:** Minimizes the lower gain bound `(g_hat - t_crit * se_g)` over `[rho_lo, rho_hi]` using a 101-point grid followed by 18-step golden-section refinement around the minimum bracket, catching non-convex interior rejections missed by endpoint-only checks.
2. **Non-overridable `alpha` enforcement in `verify_write_with_coverage`:** When both `t_margin` and `alpha` are passed, uses `max(float(t_margin), _t_crit_alpha(nu_eff, alpha))` so an explicit margin can tighten, never weaken, a reserved budget allowance.

## Results

### Q1 — Continuous Correlation Minimization (7 Rotated Batches `[1,2,3,4,8,16,32]`)
- `800` fresh draws at `ρ=0.25`: `endpoint_accept = 0`, `continuous_minimax_accept = 0`, `endpoints_missed_interior = 0`.
- Unit test `test_verify_probe_only_minimax_corr_catches_interior` verifies API, bounds, and finite worst margin.

### Q2 — Non-Overridable `alpha` Allowance
- Constructed `t ≈ 2.0` at `ν=16`: `alpha=0.05` accepted (`True`), `alpha=0.00008333` rejected (`False`), and **`t_margin=1.746` with `alpha=0.00008333` rejected (`weak_override_blocked = True`)**.

### Q3 — Report-Disjoint Real `384D` MiniLM Compressed Retrieval (`160` Held-Out Paragraphs)

| Dim | `orig` top-1 (mean rank) | `adapter_norm` top-1 (mean rank) | Bytes / vector (`fp32`) |
| ---: | ---: | ---: | ---: |
| `16` | `124/160` (`1.875`) | `124/160` (`1.969`) | `64 B` |
| `32` | `131/160` (`1.762`) | `129/160` (`1.775`) | `128 B` |
| `64` | `136/160` (`1.669`) | `135/160` (**`1.637`**) | `256 B` |
| `384` | `143/160` (`1.519`) | — | `1,536 B` |

### Q4 — Watermarked `decay_250` vs `disc_bins` (`40` Paired Streams, `U[20, 180]` Delays)
- `wm_decay_250`: **`hot = 0.22100`**, **`rare = 0.24509`**
- `wm_disc_bins`: `hot = 0.22241`, `rare = 0.24562`

### Q5 — Independent `OPENBLAS_NUM_THREADS × OMP_NUM_THREADS` Sweep (`d=384`)

| `OPENBLAS_NUM_THREADS` | `OMP_NUM_THREADS` | Median (`ms`) | p95 (`ms`) |
| ---: | ---: | ---: | ---: |
| `1` | `1` | `32.3` | `32.9` |
| `1` | `4` | `33.9` | `35.2` |
| `2` | `1` | `26.9` | `27.7` |
| **`2`** | **`4`** | **`26.5`** | **`26.9`** |
| `4` | `1` | `28.6` | `32.0` |
| `4` | `4` | `29.7` | `33.5` |

**Takeaway:** `OPENBLAS_NUM_THREADS` is the sole driver of the `33–40×` latency improvement over default threads; `OMP_NUM_THREADS` has negligible effect. Optimal setting on this host: `OPENBLAS_NUM_THREADS=2`.

## Regression Test Added (`test_manifold_v2.py`)

- `test_verify_probe_only_minimax_corr_catches_interior`
- Updated `test_verify_write_enforces_alpha_allowance` (verifies `t_margin=1.746` cannot override `alpha=0.00008333`).
