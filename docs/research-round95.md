# Research Round 95 — Closing the Four Remaining `overnight.py` Items

- **Baseline commit:** `ae5d7c089cf6c55e23837e320e1d549891f59a62`
- **Script:** `research_round95.py` (`SHA-256: 959ac31c2238c9f30831079293eb7c99948b5244b72c18c1edb97353f3e6a46a`)
- **Artifact:** `runs_v3/research_round95/results.json` (`SHA-256: 2e84fdb2b50d6136e476af6925d1cba69641ddd030cfdf2071a9f4b89c17e4d2`, verified against `runs_v3/research_round95/MANIFEST.sha256`)
- **Runtime:** `12.75 s` (`exit 0`)

This round closes the remaining four open items from the `overnight.py` pilot (review commit `9a2f375`) using strictly disjoint calibration and evaluation seeds.

## Q1 — Repeated Overlapping Recall Attempts (16 windows)

Parameters: `d=64`, `k=128`, `stride=32`, 16 overlapping windows, `600` calibration trajectories (`95100..95699`), `400` evaluation trajectories (`96000..96399`).

Thresholds:
- `naive` (single-window 97.5th percentile): `0.365986`
- `bonf_hi` (single-window `1 - 0.025/16` percentile): `0.588153`
- `seq_min95` (trajectory-min 95th percentile, logged for reference): `-0.116562`
- `consec2_q70` (single-window 70th percentile, 2 consecutive windows): calibrated in-script

| Policy | `gen_0.0` (accept) | `wrong_0.15` (false accept) | `wrong_0.30` (false accept) |
| --- | ---: | ---: | ---: |
| `naive_any16` | `1.000` | `1.000` | `0.630` |
| `all16_bonf` | `0.975` | `0.535` | `0.000` |
| `consec2_q70` | `1.000` | `0.698` | `0.005` |
| `seq_max_lt_bonf` | `0.975` | `0.535` | `0.000` |

**Takeaway:** `all16_bonf` / `seq_max_lt_bonf` eliminates false accepts at `strength=0.30` (`0.630 → 0.000`) and cuts `strength=0.15` nearly in half (`1.000 → 0.535`) while keeping genuine acceptance at `0.975`. `consec2_q70` keeps genuine acceptance at `1.000` with `wrong_0.30=0.005`.

## Q2 — Multi-Axis `max-T` Recall Discrimination

Parameters: `d=64`, `k=128`, `600` calibration windows and `400` paired evaluation windows per cell across rotation angles `{0°, 30°, 60°, 90°}`.

| Axes (`k`) | `thr_97.5` | `0°` wrong | `30°` wrong | `60°` wrong | `90°` wrong |
| --- | ---: | ---: | ---: | ---: | ---: |
| `k=1` | `+0.386` | `0.1025` | `0.2175` | `0.7525` | `0.9850` |
| `k=2` | `+0.414` | `0.1350` | `0.0025` | `0.0000` | `0.0000` |
| `k=4` | `+0.492` | `0.2075` | `0.0150` | `0.0000` | `0.0000` |

**Takeaway:** Extending the input-dependent statistic to `max-T` over `k=2` axes collapses orthogonal (`90°`) false acceptance from `98.5%` to `0.0%` and `60°` from `75.3%` to `0.0%`. Adding extra unused axes (`k=4`) raises the null threshold and slightly inflates `0°` false accepts (`0.135 → 0.208`), so `k=2` is the best tested operating point here.

## Q3 — Rare-Knowledge Protection via Local Hedge Weights

Parameters: `200` seeds, `600` steps per seed, `10%` rare fact (`fid=1`, truth `0`) vs `90%` common fact (`fid=0`, truth `prop`) with opposite reliability.

| Policy | Common MSE (`fid=0`) | Rare MSE (`fid=1`) |
| --- | ---: | ---: |
| `shared` | `0.2523` | `0.2482` |
| `local` | `0.2517` | `0.0073` |
| `fixed` | `0.6202` | `0.0452` |

**Takeaway:** Per-fact local Hedge weights cut rare-fact MSE by `33.8×` vs shared global Hedge (`0.2482 → 0.0073`) without degrading common-fact MSE (`0.2523 → 0.2517`).

## Q4 — Zero-Residual Guard Floor Sweep

Exact `input_dependent_T` values for `c * R` across scales `c ∈ {1.0, 1e-4, 1e-6, 1e-7, 1e-10, 0.0}` comparing `ee < 1e-12` vs `ee < 1e-24`:

| Floor | `1.0` | `1e-4` | `1e-6` | `1e-7` | `1e-10` | `0.0` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `1e-12` | `1.855408` | `1.855408` | `1.855408` | `0.0` | `0.0` | `0.0` |
| `1e-24` | `1.855408` | `1.855408` | `1.855408` | `1.855408` | `1.855408` | `0.0` |

**Takeaway:** The existing `1e-12` guard zeroes out genuine scale-invariant signal starting at `c = 1e-7` (`ee ~ 1e-14`), while `1e-24` preserves full precision down through `c = 1e-10` and still cleanly guards exact zero (`0.0`). Applying `1e-24` inside `manifold_v2.py:input_dependent_T` remains a clean optional follow-up.

## Verification

- `cd runs_v3/research_round95 && sha256sum -c MANIFEST.sha256` → `results.json: OK`
- Untracked `seed_*.json` files under `runs_v3/overnight_r92_check/` and `runs_v3/overnight_r93_check/` were intentionally left uncommitted.
