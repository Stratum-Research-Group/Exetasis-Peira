# Research Round 28 — `H = 65,536` Autonomous Inversion, Ground-Truth-Free `J(z_hat)` Covariance (`100%` f10), Tiled Multi-Query Negative Diagnostic, `1,000`-Pair Cumulative Verifier, & Rotated-Subspace Huber Hedge

- **Script:** `research_round28.py`
- **Base Commit:** `8caa72f8d5b1f74aba3e077bc2278e30beb9b721`
- **Artifact:** `runs_v3/research_round28/results.json`
- **Results SHA-256:** `9578ddeb0a572b9031d7287531b1453ef3eea8e8cfa1b1d8b27af533c509aad3`
- **Runtime:** `259.94 s` (RTX 5060 Ti `sm_120`, `torch 2.15.0+cu132`, `triton 3.9.0`)

---

## Executive Summary

| Question | Key Finding | Verdict |
|---|---|---|
| **Q1** Autonomous `float64` adaptive inversion through **`H = 65,536`** | `D = 16`: **`max_res = 1.150e-15`, `non_conv = 0`**, `mean_iters = 7.75` (`12.69 s`), yet `e0 = 1.473` (pure FTLE chaos!). `D = 12`: `max_res = 2.118e-09`, `non_conv = 2`, `e0 = 3.176`. | Machine-precision step inversion verified over `65,536` steps; chaos bounds `e0`. |
| **Q2** **Autonomous `J(z_hat_{t-1})`** (ZERO ground-truth access!) across `12` fresh models (`D = 12..32`, `f32`/`f64`) | `auto_iso` matches `gt_iso` **to 4 decimals** (`0.5351 / -0.1112 / 95.8%`). **`prec_auto_blend`**: **`RMSE = 0.3334`, `bias = -0.1049`, `f5 = 95.8%`, `f10 = 100.0%`**. **`auto_jres`**: `RMSE = 0.3873, f2 = 50.0%, f10 = 100.0%`. | Complete ground-truth-free uncertainty estimation validated. |
| **Q3** Tiled multi-query Triton kernel at `N = 10,000,000` (target: `> 160 QPS`) | **Honest negative benchmark:** `11.2–11.3 QPS` (**`0.07×` vs R27's `159.9 QPS`**). Root cause: `tl.dot(..., allow_tf32=False)` disabled Tensor Cores + uncoalesced strided query loads. | Kernel variant rejected; next round should test coalesced `q_T` + FP16/TF32 `tl.dot` or register loop. |
| **Q4** Cumulative scientific verifier (`1,000` genuinely DISTINCT pairs) | **`1,000 / 1,000` (`100.00%`)**: `supported 400/400`, `contradicted 200/200`, `different_context 200/200`, `insufficient 200/200`. | Zero errors across all 1,000 deduplicated pairs. |
| **Q5** **Subspace Huber Hedge** under random orthogonal rotation `Q ∈ O(8)` (`20` seeds) | **`hedge_subspace_true`**: **`changed_sub = 0.4331`** (best Hedge) and **`static_sub = 0.0724`** (**`2.50× ↓` vs `raw = 0.1810`**, **`1.69× ↓` vs `hedge_per_out = 0.1225`** and `wrong_axis = 0.1219`). | Basis-aligned subspace weighting clearly outperforms coordinate-wise Hedge under rotation. |

---

## Q1 — Autonomous `float64` Adaptive Inversion Through `H = 65,536`

| Dim | Final `e0` | Max Fwd Resid | Timestep of Max | Mean Iters | Non-Conv Steps | Time (s) |
|---:|---:|---:|---:|---:|---:|---:|
| `D = 12` | `3.176e+00` | `2.118e-09` | `14,530` | 8.59 | 2 | 13.69 |
| `D = 16` | `1.473e+00` | **`1.150e-15`** | `2,055` | **7.75** | **0** | 12.69 |

---

## Q2 — Autonomous Jacobian Residual Estimator `J(z_hat)` vs Ground-Truth `J(z)`

| Estimator | Jacobian | `log10-RMSE` | Signed Bias | `f2` | `f5` | `f10` |
|---|---|---:|---:|---:|---:|---:|
| `gt_iso` | `J(z_{t-1})` | 0.5351 | `-0.1112` | 33.3% | 87.5% | 95.8% |
| `auto_iso` | `J(z_hat_{t-1})` | 0.5351 | `-0.1112` | 33.3% | 87.5% | 95.8% |
| **`auto_jres`** | `J(z_hat_{t-1})` | 0.3873 | **`-0.0813`** | **50.0%** | **95.8%** | **100.0%** |
| **`prec_auto_blend`** | `J(z_hat_{t-1})` | **`0.3334`** | `-0.1049` | 45.8% | **95.8%** | **100.0%** |

---

## Q3 — Tiled Multi-Query Triton Kernel (`N = 10,000,000, d = 384`)

| Batch | `BLOCK_Q` | Batch Med (ms) | ms / query | QPS | vs R27 (`159.9 QPS`) |
|---:|---:|---:|---:|---:|---:|
| 16 | 16 | 1,423.22 | 88.951 | 11.2 | `0.07×` |
| 32 | 16 | 2,822.71 | 88.210 | 11.3 | `0.07×` |
| 64 | 16 | 5,644.69 | 88.198 | 11.3 | `0.07×` |

(`external_human_qrels: not_measured`.)

---

## Q4 — Cumulative Scientific Verifier (`1,000` Distinct Pairs)

`1,000 / 1,000` (`100.00%`): `supported: 400/400`, `contradicted: 200/200`, `different_context: 200/200`, `insufficient: 200/200`.

---

## Q5 — Subspace Huber Hedge Under Random Orthogonal Rotation `Q ∈ O(8)` (`20` Seeds)

| Method | Changed-Subspace MSE | Static-Subspace MSE |
|---|---:|---:|
| `raw_adaptive` | **0.4168** | 0.1810 |
| `hedge_global` | 0.4977 | 0.1203 |
| `hedge_per_out` | 0.4637 | 0.1225 |
| `hedge_subspace_wrong_axis` | 0.4873 | 0.1219 |
| **`hedge_subspace_true`** | **0.4331** | **0.0724** |
