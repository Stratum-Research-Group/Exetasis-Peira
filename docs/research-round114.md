# Research Round 114 — Addressing Review Commit `fb36530`

- **Baseline commit:** `fd3643ad2b1b3e4dd55fa5677df8f624fba7568f`
- **Review addressed:** `imf-engineering-review-temp` @ `fb365306a151d25f6f6423c66c71`
- **Script:** `research_round114.py`
- **Artifact:** `runs_v3/research_round114/results.json` (`SHA-256: bf1d3f4d3cdacb6a911e6b1c6e1b776cc2a886cd1c23f24eb355e09829b4b4f0`, verified against `runs_v3/research_round114/MANIFEST.sha256`)
- **Runtime:** `43.20 s` (`exit 0`, `OPENBLAS_NUM_THREADS=2`)
- **Unit tests:** `47/47 OK` (`test_manifold_v1.py` + `test_manifold_v2.py` in `0.507 s`)

## Code Changes (`manifold_v2.py`)

- Extracted `_eval_probe_only(...) -> (ok, reason, g_hat, se_g, margin)` as the single source of truth for retained rank, residual DOF `nu_p = B - rank`, coverage, cutoff, and signed margin.
- Updated `verify_probe_only` and `verify_probe_only_minimax_corr` to call `_eval_probe_only` directly, eliminating the matrix-width DOF bug (`X_probe.shape[1]`) and guaranteeing bit-for-bit invariance under zero-padded columns.

## Results

### Q1 — Zero-Padding Invariance (`1` Column vs `6` Columns With `5` Zeros)
- `exact_match = True`, **`margin_abs_diff = 0.00e+00`**.

### Q2 — Properly Specified Linear Model (`Y_k = β Q_k + noise`, `ρ=0.25`, `4,000` Trials/Row)

| `β` | Endpoints | **101-pt continuous minimax** | Known `ρ` | Interior rejections caught |
| ---: | ---: | ---: | ---: | ---: |
| `0.13` | `0.67%` | **`0.67%`** | `1.25%` | `0` |
| `0.15` | `2.62%` | **`2.57%`** | `4.90%` | **`2`** |
| `0.19` | `20.25%` | **`20.00%`** | `31.52%` | **`10`** |
| `0.25` | `73.98%` | **`73.82%`** | `87.80%` | **`6`** |

### Q3 — `INT8` vs `FP32` PCA Compression (Report-Disjoint Real `384D` MiniLM, `160` Eval Docs)

| Representation | Payload bytes/vec | Top-1 | Mean rank | MRR |
| --- | ---: | ---: | ---: | ---: |
| `32D_FP32` | `128 B` | `127/160` | `1.7812` | `0.8610` |
| **`128D_INT8`** | **`128 B`** | **`139/160`** | **`1.5625`** | **`0.9079`** |
| `64D_FP32` | `256 B` | `135/160` | `1.6500` | `0.8896` |
| **`384D_INT8`** | **`384 B`** | **`144/160`** | **`1.5125`** | **`0.9261`** |
| `384D_FP32` | `1,536 B` | `143/160` | `1.5188` | `0.9230` |

**Takeaway:** At equal `128 B/vec`, `128D_INT8` gains **+12 top-1 hits** over `32D_FP32`. `384D_INT8` cuts storage **75%** relative to `384D_FP32` with zero aggregate retrieval loss (`144/160` vs `143/160`).

### Q4 — Continuous Minimax Latency (`OPENBLAS_NUM_THREADS=2`, `50` Calls)
- **`median = 7.51 ms`**, **`p95 = 8.44 ms`**.

## Regression Test Added (`test_manifold_v2.py`)

- `test_verify_probe_only_minimax_zero_padding_invariant`
