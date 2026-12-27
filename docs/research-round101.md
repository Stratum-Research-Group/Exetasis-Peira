# Research Round 101 — Addressing Review Commit `cf57cdf`

- **Baseline commit:** `376e70bfce05bbe024406151124ee8704e052893`
- **Review addressed:** `imf-engineering-review-temp` @ `cf57cdfbe61414c7f253d6384023f3b2363fbef8`
- **Script:** `research_round101.py`
- **Artifact:** `runs_v3/research_round101/results.json` (`SHA-256: 7f34b64e6eb830860ac6e014d71479e46323e18fabff883dd68b5665880c3bcf`, verified against `runs_v3/research_round101/MANIFEST.sha256`)
- **Runtime:** `24.65 s` (`exit 0`)
- **Unit tests:** `32/32 OK` (`test_manifold_v1.py` + `test_manifold_v2.py` in `0.270 s`)

## Code Update (`manifold_v2.py`)

- Added input-consistency validation to `grouped_T(R_m, X_m, group_ids, input_tol=1e-5)`: raises `ValueError` if rows sharing a group ID disagree beyond `input_tol` instead of silently taking row 0.
- Added regression assertion in `test_manifold_v2.py:test_grouped_T_singletons_and_zero_guard`.

## Results

### Q1 — Fitted-Candidate Recalibration (`800` Disjoint Cal / `1,000` Fresh Eval)
Orthogonal Procrustes fits from noisy training samples (`d=16`, `n_ev=64`, `σ=0.05`).

| `n_fit` | `thr_recal` | Orig current | Recal current | `2°` rot | `5°` rot | `10°` rot | `20°` rot |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `32` | `1.2307` | `0.000` | **`0.925`** | `0.790` | `0.056` | `0.000` | `0.000` |
| `64` | `0.7040` | `0.006` | **`0.958`** | `0.677` | `0.002` | `0.000` | `0.000` |
| `128` | `0.4193` | `0.221` | **`0.949`** | `0.506` | `0.000` | `0.000` | `0.000` |
| `256` | `0.2729` | `0.609` | **`0.950`** | `0.348` | `0.000` | `0.000` | `0.000` |

### Q2 — Pre-Feedback Retrieval on Independent Noisy Queries (`delay=10`, `5` Changing / `15` Unrelated Docs)
Fitted candidates (`n_fit=64`), held-out verification residuals, explicit `1e-12` tie tolerance, exact realized-count-matched random control.

| Arm | Mean served MSE | Mean noisy-query rank | Useful / Harmful / Neutral |
| --- | ---: | ---: | ---: |
| `feedback_only` | `0.7781` | `4.46` | `0 / 0 / 0` |
| `forced_reject` | `0.7481` | `4.46` | `0 / 0 / 0` |
| `gate_disabled` | `0.9732` | `5.06` | `1,200 / 5,200 / 0` |
| `random_exact_count` | `0.4814` | `2.26` | `223 / 947 / 0` |
| **`gate_enabled`** | **`0.1791`** | **`1.19`** | **`1,170 / 0 / 0`** |

### Q3 — Imperfect Repeat Identities (`grouped_T` Split-Pair Sensitivity, `1,000` Fresh Windows)

| `ρ` | `split=0` | `split=6` | `split=13` | `split=32` |
| ---: | ---: | ---: | ---: | ---: |
| `0.00` | `0.972` | `0.972` | `0.970` | `0.972` |
| `0.25` | `0.973` | `0.961` | `0.942` | `0.821` |
| `0.50` | `0.964` | `0.937` | `0.875` | `0.555` |

### Q4 — Balanced Reliability × Frequency (`delay=100`, `25%` Audit Prob)
`50` hot (`90%`) and `50` rare (`10%`) facts; half of each group reliable independently of frequency.

| Policy | Balanced hot MSE | Balanced rare MSE |
| --- | ---: | ---: |
| `global` | `0.2647` | `0.2629` |
| `pooled_50` | `0.2264` | `0.2703` |
| `count_weighted` | `0.2269` | `0.2592` |
| `local` | `0.2112` | `0.3003` |
| **`adaptive_loss_blend`** | **`0.2168`** | **`0.2675`** |

**Takeaway:** `adaptive_loss_blend` strictly dominates `pooled_50` on **both** hot (`0.2264 → 0.2168`) and rare (`0.2703 → 0.2675`) facts while avoiding `local`'s severe rare-fact penalty (`0.3003 → 0.2675`).
