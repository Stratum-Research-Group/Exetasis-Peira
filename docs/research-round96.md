# Research Round 96 — Experiments 7–10 (`9a2f375`) & `1e-24` Guard Floor

- **Baseline commit:** `629f1d2d18d478d0d4a931aa3b46b0916ce224e4`
- **Script:** `research_round96.py`
- **Artifact:** `runs_v3/research_round96/results.json` (`SHA-256: 47ce56ccc1227fa9124d56d3d244e1a300299d882cb8b450aedc488b67b2e155`, verified against `runs_v3/research_round96/MANIFEST.sha256`)
- **Runtime:** `35.61 s` (`exit 0`)
- **Unit tests:** `23/23 OK` (`test_manifold_v1.py` + `test_manifold_v2.py` in `0.140 s`, including new `test_input_dependent_T_scale_guard_floor`)

## Code Update

- Applied the Round 95 Q4 finding to `manifold_v2.py:input_dependent_T`: lowered the zero-residual guard floor from `ee < 1e-12` to `ee < 1e-24`.
- Added `test_input_dependent_T_scale_guard_floor` in `test_manifold_v2.py` confirming full scale-invariant recovery down through `1e-10` while returning `0.0` at exact zero.

## E7 — Selection Bias in Autonomous Evidence Auditing (Critical)

Parameters: `200` seeds, `400` steps/seed, `d=8`, matched expected audit budget `~25%` (`~100` checks/seed). Large proposals (`mag=1.0`, `25%` rate) have low reliability (`0.15` / `0.05`); small proposals (`mag=0.25`) have regime-dependent reliability (`0.80` / `0.20`).

| Policy | Mean served MSE | Mean `λ` abs error | Mean audits |
| --- | ---: | ---: | ---: |
| `biased_only_big` | `0.0403` | `0.0724` | `99.8` |
| `uniform` | `0.0397` | `0.0500` | `100.0` |
| `ipw_stratified` | `0.0391` | `0.0356` | `99.9` |

**Takeaway:** Inverse-probability-weighted stratified auditing (`ipw_stratified`) cuts Hedge weight estimation error in half relative to disagreement-biased auditing (`0.0724 → 0.0356`) and improves served MSE (`0.0403 → 0.0391`) at identical audit cost.

## E8 — Preventing Continuous Interruptions from Blocking Learning (High)

Parameters: `20` seeds, `256` steps/seed, `d=64`, `r=16` on `InterruptibleRangefinderV2`.

| `p_int` | Policy | Mean `late_err` | Mean `fits` | Mean `resets` |
| ---: | --- | ---: | ---: | ---: |
| `0.00` | `naive_reset` / `cooldown_cap` / `pause_resume` | `0.0367` | `4.00` | `0.0` |
| `0.05` | `naive_reset` | `0.0367` | `2.45` | `10.5` |
| `0.05` | `cooldown_cap` | `0.0367` | `4.60` | `4.1` |
| `0.05` | `pause_resume` | `0.0367` | `3.35` | `10.5` |
| `0.15` | `naive_reset` | `0.0367` | `1.10` | `29.6` |
| `0.15` | `cooldown_cap` | `0.0367` | `5.75` | `5.5` |
| `0.15` | `pause_resume` | `0.0367` | `2.60` | `29.6` |
| `0.30` | `naive_reset` | `0.0367` | `1.00` | `58.9` |
| `0.30` | `cooldown_cap` | `0.0367` | `6.00` | `6.0` |
| `0.30` | `pause_resume` | `0.0367` | `2.30` | `58.9` |

**Takeaway:** Under `30%` interruption rate, `naive_reset` completely starves challenger fitting (`1.00` fit, `58.9` resets). Both `cooldown_cap` (`6.00` fits, `6.0` resets) and `pause_resume` (`2.30` fits) restore forward progress.

## E9 — Knowledge Reversal, Retraction & Historical Recovery (High)

Parameters: `200` seeds, `d=8`, sequence `A → commit(B, v2) → retract(A, v4..v7) → replay(B, v1..v3)` on `VersionedProvisionalMemoryV2`.

- **Stale replay commits blocked:** `600/600` (`100.0%`)
- **Mean distance to `A` after retraction:** `0.1001`
- **Replay exact invariance (`atol=1e-12`):** `True`

## E10 — Optimal Evidence Allocation Between Calibration and Recall (High)

Parameters: fixed total evidence budget `N=512`, `d=64`, `400` disjoint evaluation windows per split ratio `c` (`cal = round(c*N)`, `rec = N - cal`).

| Split `c` | `n_cal` | `n_rec` | Genuine accept | `wrong_0.15` | Youden `J` | `thr_sd` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0.150` | `77` | `435` | `0.882` | `0.018` | `0.865` | `0.110` |
| `0.250` | `128` | `384` | `0.920` | `0.048` | **`0.873`** | `0.089` |
| `0.375` | `192` | `320` | `0.950` | `0.172` | `0.777` | `0.083` |
| `0.500` | `256` | `256` | `0.958` | `0.295` | `0.663` | `0.078` |
| `0.625` | `320` | `192` | `0.945` | `0.475` | `0.470` | `0.078` |
| `0.750` | `384` | `128` | `0.960` | `0.657` | `0.302` | `0.069` |

**Takeaway:** Allocating `25%` of the evidence budget to calibration and `75%` to recall (`c=0.250`) maximizes discrimination (`J=0.873`). Over-allocating to calibration reduces threshold variance (`0.110 → 0.069`) but sharply degrades recall power (`wrong_0.15` rises from `0.048 → 0.657`).

## Verification

- `cd runs_v3/research_round96 && sha256sum -c MANIFEST.sha256` → `results.json: OK`
- `~/clutch-venv/bin/python -m unittest test_manifold_v1.py test_manifold_v2.py -v` → `Ran 23 tests in 0.140s — OK`
- Untracked `seed_*.json` files under `runs_v3/overnight_r92_check/` and `runs_v3/overnight_r93_check/` were intentionally left uncommitted.
