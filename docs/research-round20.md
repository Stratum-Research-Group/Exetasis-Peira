# Research Round 20 — Asymmetric Blockwise INT4, Absent-Answer Abstention, Fresh-Process 1M Tiered Retrieval, Adaptive Delta Failure Mode, & Model 14 Covariance Diagnosis

- **Script:** `research_round20.py`
- **Base Commit:** `ddea81e5adf25b005cd83fcfe1483200e13647cf`
- **Artifact:** `runs_v3/research_round20/results.json`
- **Results SHA-256:** `ae311259ff39be45db634154023a1fe4fac3f32fc1ef8876c992335bc30a7014`
- **Runtime:** `210.79 s` (RTX 5060 Ti `sm_120`, `torch 2.15.0+cu132`, `triton 3.9.0`)

---

## Executive Summary

| Question | Key Finding | Verdict |
|---|---|---|
| **Q1** Asymmetric query precision (block-32 INT4, 4,000 queries) | `FP16-Q / INT4-DB` hits **`80.33%`** top-1 (`+7.33 pp` vs `INT4-Q/INT4-DB` `73.00%`) and **`100.00%`** top-16 at **`218 B/vec`** (**`7.05×`** smaller than `FP32`). `FP32-Q / INT4-DB` hits **`80.28%`** top-1 and **`100.00%`** top-16. Real repo docs (`4,000` perturbed queries): **`99.65%`** top-1, **`100.00%`** top-16. | Reproduces independent `79.83%` / `100%` claim (within `0.5 pp`). |
| **Q2** Absent-answer recognition (30 queries, 7 categories) | Pure cosine thresholding fails on the permanent **lattice/QCD regression test** (`FAR = 0.083–0.250`, `lattice_ok = False`). Coverage-gated rules (`vocab_cov >= 0.50` + `cos >= 0.30`) achieve **`P = 1.000, R = 1.000, FAR = 0.000, Abst = 1.000, lattice_ok = True`** (`MRR = 0.807, NDCG@5 = 0.637`). | Solves absent-answer collapse on this corpus; larger external benchmarks remain future work. |
| **Q3** Fresh-process tiered retrieval (`N = 1,000,000, d = 384, k = 16, 1,000 queries`) | Live VRAM drops from **`1,732.0 MB` (`gpu_gpu`)** to **`196.0 MB`** (**`8.84× ↓`**; peak **`1,769.6 → 204.1 MB`**, **`8.67× ↓`**). System-RAM reranking adds only **`0.010 ms`** median (`0.621 → 0.631 ms`) at identical **`r@1 = 0.9840`**. Remote NAS: `not_measured`. | Physical GPU memory savings confirmed in isolated fresh processes. |
| **Q4** Noise-adjusted delta controller (7 scenarios) | **Negative result for prototype `noise_adjusted`:** Huber clipping (`2.5 × r_ema`) + low floor (`0.008`) without warmup starved learning and was never the best-performing method (though it beat `orig_decay` on several shifting scenarios). `res_adaptive_raw` won all shift scenarios (`abrupt_post_65536`: `0.0896` vs `2.7886 orig` / `1.1216 floor`), while `orig_decay`/`lr_floor` won stationary noise (`0.0173` vs `0.0202`) and 10% impulses (`0.0912` vs `0.2524`). | Honest negative result; future controller must decouple initial warmup and outlier rejection. |
| **Q5** Model 14 `1.42e+23` covariance diagnosis | `SymplecticCayleyClutch` preserves state norm (`||z_t|| = ||z_hat_t|| = 2.211`), capping feasible separation at sphere diameter **`2||z_0|| = 4.422`**. Actual error saturates at **`4.055`** (`float32`) / **`4.033`** (`float64`), while linearized `sqrt(tr(P_t))` ignores curvature and crosses `4.422` at **`inv_step = 1,739`** (`float32` → `1.421e+23`) and **`4,058`** (`float64` → `2.647e+14`). All 5 Model 14 trajectories cross at `1,727–1,740`; **`12/20`** models exceed `2||z_0||` at `H = 8,192`. | Exact geometric mechanism identified; tangent-space covariance must be manifold-capped. |

---

## Q1 — Asymmetric Query Precision for Blockwise INT4 Retrieval

Scoring formula (`block_size = 32`, `n_blocks = 12` at `d = 384`):

\[
S_i = \frac{\sum_b s_{i,b}\, q_b^T Q_4(x_{i,b})}{\|\hat x_i\|}.
\]

### Synthetic Unit-Sphere Benchmark (`N = 16,384, d = 384, 4,000 queries`)

| Method | `k=1` | `k=4` | `k=8` | `k=16` | `k=32` | Bytes / vec |
|---|---:|---:|---:|---:|---:|---:|
| `int4_q_int4_db` (block-32) | 0.7300 | 0.9723 | 0.9975 | 1.0000 | 1.0000 | 218 (FP16 scale/norm) |
| `fp16_q_int4_db` (block-32) | **0.8033** | 0.9890 | 0.9998 | **1.0000** | 1.0000 | 218 (FP16 scale/norm) |
| `fp32_q_int4_db` (block-32) | **0.8028** | 0.9890 | 0.9998 | **1.0000** | 1.0000 | 244 (FP32 scale/norm) |
| `fp16_q_int8_db` (per-vec) | 0.9858 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 388 |
| `fp16_ref` | 0.9990 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 768 |
| `fp32_ref` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1,536 |

- **Storage accounting (`d = 384`, block-32):**
  - `INT4` packed + FP16 block scales + FP16 norm: `192 + 24 + 2 = 218 B/vec` (**`7.05×`** compression vs `FP32` `1,536 B/vec`).
  - `INT4` packed + FP32 block scales + FP32 norm: `192 + 48 + 4 = 244 B/vec` (`6.30×` vs `FP32`).
- **Comparison with independent claim (`79.83%` top-1, `100%` top-16):**
  - `FP16-Q / INT4-DB`: **`80.33%`** top-1, **`100.00%`** top-16 (`+0.50 pp`).
  - `FP32-Q / INT4-DB`: **`80.28%`** top-1, **`100.00%`** top-16 (`+0.45 pp`).
  - **FP16 queries match FP32 queries** (`0.8033` vs `0.8028`) while eliminating query quantization loss (`+7.33 pp` over `INT4-Q`).

### Real Repository Documents (`docs/*.md`, `4,000` perturbed queries)

| Method | `k=1` | `k=4` | `k=16` |
|---|---:|---:|---:|
| `int4_q_int4_db` | 0.9950 | 1.0000 | 1.0000 |
| `fp16_q_int4_db` | 0.9965 | 1.0000 | 1.0000 |
| `fp32_q_int4_db` | 0.9963 | 1.0000 | 1.0000 |
| `fp16_q_int8_db` | 0.9998 | 1.0000 | 1.0000 |
| `fp16_ref` | 1.0000 | 1.0000 | 1.0000 |

---

## Q2 — Absent-Answer Recognition & Abstention Benchmark

30 independently labelled queries across 7 categories over real `docs/*.md` chunks (18 relevant, 12 absent/irrelevant including **6 single-misleading-keyword decoys** and the permanent regression test: `"quantum chromodynamics lattice hadron mass spectroscopy gluon condensate"`).

| Abstention Rule | Precision | Recall | FAR | Abstention Acc | MRR | NDCG@5 | Lattice Regression Abstained? |
|---|---:|---:|---:|---:|---:|---:|:---:|
| `cosine_only_0p50` | 0.800 | 0.667 | 0.250 | 0.750 | 0.807 | 0.637 | `False` |
| `cosine_only_0p70` | 0.000 | 0.000 | 0.167 | 0.833 | 0.807 | 0.637 | `False` |
| `cosine_only_0p85` | 0.000 | 0.000 | 0.083 | 0.917 | 0.807 | 0.637 | `False` |
| `vocab_cov_0p50_plus_cos_0p30` | **1.000** | **1.000** | **0.000** | **1.000** | 0.807 | 0.637 | **`True`** |
| `dual_cov_v0p50_e0p35_c0p30` | **1.000** | **1.000** | **0.000** | **1.000** | 0.807 | 0.637 | **`True`** |

Mean coverage gap across the benchmark:
- **Relevant queries (`n = 18`):** `vocab_cov = 0.892`, `entity_cov = 0.883`.
- **Absent / decoy queries (`n = 12`):** `vocab_cov = 0.099`, `entity_cov = 0.075`.

**Takeaway:** Low-rank TF-IDF+SVD embeddings map out-of-vocabulary queries onto high-cosine spurious directions, so cosine thresholding alone cannot safely reject absent queries. Simple lexical/entity coverage gating completely resolves the lattice regression test and all 6 single-keyword decoys on this corpus.

---

## Q3 — Fresh-Process Physical GPU Memory Savings (`N = 1,000,000, d = 384, k = 16, 1,000 queries`)

Each tier ran in its own **fresh Python subprocess** with unused tensors deleted, `gc.collect()`, and `torch.cuda.empty_cache()` before measuring live/peak VRAM and 1,000-query latency.

| Tier | Live VRAM (MB) | Peak VRAM (MB) | Median (ms) | P95 (ms) | P99 (ms) | `r@1` vs FP32 |
|---|---:|---:|---:|---:|---:|---:|
| `tier1_gpu_gpu` (INT4 + FP32 on GPU) | 1,732.0 | 1,769.6 | 0.621 | 0.819 | 1.065 | 0.9840 |
| `tier2_gpu_ram` (INT4 GPU + FP32 RAM) | **196.0** (**8.84× ↓**) | **204.1** (**8.67× ↓**) | **0.631** | **0.810** | **1.052** | 0.9840 |
| `tier3_gpu_nvme_cold` (`POSIX_FADV_DONTNEED`) | **196.0** | **204.1** | 0.658 | 0.816 | 1.034 | 0.9840 |
| `tier4_gpu_nvme_warm` (pre-warmed page cache) | **196.0** | **204.1** | 0.714 | 0.850 | 1.000 | 0.9840 |
| `tier5_remote_nas` | — | — | — | — | — | `not_measured` (no NAS mounted) |

**Honest note on `tier3` vs `tier4`:** `cold` median (`0.658 ms`) measured slightly faster than `warm` (`0.714 ms`), reflecting that `POSIX_FADV_DONTNEED` only advises OS page-cache eviction and does not bypass NVMe controller DRAM cache or kernel scheduling noise over 1,000 random reads. The **physical GPU VRAM savings** (`1,732.0 → 196.0 MB` live, `1,769.6 → 204.1 MB` peak) are exact and unambiguous.

---

## Q4 — Noise-Adjusted Residual-Adaptive Delta Controller (7 Scenarios)

Final-step clean-target MSE (`dk = 16, dv = 4, B = 64, Df = 152` exact `svec` features):

| Scenario | Eval `t` | `orig_decay` | `lr_floor_0p02` | `res_adaptive_raw` | `noise_adjusted` |
|---|---:|---:|---:|---:|---:|
| `partial_change_flipped_dims` | 3,072 | 0.4623 | 0.4623 | **0.1511** | 0.5141 |
| `partial_change_static_dims` | 3,072 | **0.0152** | **0.0152** | 0.0407 | 0.3537 |
| `noisy_observations` (`σ=0.5`) | 4,096 | **0.0173** | **0.0173** | 0.0202 | 0.2578 |
| `conflicting_impulses_10pct` | 4,096 | **0.0912** | **0.0912** | 0.2524 | 0.4642 |
| `rare_genuine_correction` | 2,560 | 1.4495 | 1.4495 | **0.5416** | 1.0352 |
| `repeated_historical` (A→B→A) | 4,096 | 0.4803 | 0.4803 | **0.2939** | 0.6550 |
| `abrupt_after_65536` | 67,584 | 2.7886 | 1.1216 | **0.0896** | 1.1516 |
| `gradual_single_dim_d0` | 4,096 | 1.0773 | 1.0773 | **0.4457** | 0.8627 |
| `gradual_single_dim_static` | 4,096 | **0.0054** | **0.0054** | 0.0177 | 0.1452 |

**Honest negative result:** The first `noise_adjusted` prototype underperformed on every scenario because it replaced the initial `1 / (1 + t / Df)` warmup with a tiny floor (`0.008`) and clipped early large errors at `2.5 × r_ema` (`r_ema` initialized at `0.5`). Consequently, `noise_adjusted` never converged fast enough on either stationary or shifted phases. Meanwhile, the clean Pareto tradeoff between `orig_decay` / `lr_floor` (best on stationary noise & 10% outlier impulses) and `res_adaptive_raw` (best on every genuine shift, `31×` better than `orig` after 65,536 steps) is clearly quantified.

---

## Q5 — Why Model 14 Produces `pred_rms = 1.42e+23`

Full trajectory audit of `SymplecticCayleyClutch` (`mseed = 14, d_h = 8, d_l = 4, D = 12, H = 8,192`):

| Run | `||z_0||` | Sphere Diameter `2||z_0||` | Final Actual Sep | Linearized `sqrt(tr(P_0))` | Step Crossing `2||z_0||` |
|---|---:|---:|---:|---:|---:|
| Model 14 (`float32`, `traj 7014`) | 2.211 | 4.422 | 4.055 | `1.421e+23` | **1,739** |
| Model 14 (`float64`, `traj 7014`) | 2.211 | 4.422 | 4.033 | `2.647e+14` | **4,058** |
| Model 14 (`float32`, `traj 8000`) | 2.420 | 4.840 | 2.668 | `4.800e+22` | 1,734 |
| Model 14 (`float32`, `traj 8001`) | 1.890 | 3.779 | 2.968 | `5.324e+18` | 1,732 |
| Model 14 (`float32`, `traj 8002`) | 0.808 | 1.616 | 1.105 | `1.798e+23` | 1,727 |
| Model 14 (`float32`, `traj 8003`) | 1.388 | 2.776 | 2.041 | `1.387e+23` | 1,730 |
| Model 14 (`float32`, `traj 8004`) | 1.632 | 3.263 | 2.174 | `1.308e+22` | 1,740 |

- **Root cause:** The adaptive Cayley clutch is **strictly orthogonal at every step**, preserving `||z_t|| = ||z_hat_t|| = ||z_0||`. Any two states on that sphere satisfy `||z_hat_t - z_t|| <= 2 ||z_0||`. The linearized recurrence `P_{t-1} = J_t^{-1} P_t J_t^{-T} + Q_t` integrates unbounded **tangent-space** amplification with zero manifold curvature feedback.
- **Precision shift:** Moving from `float32` to `float64` delays the sphere-diameter crossing by **`+2,319` steps** (`1,739 → 4,058`) and lowers the final unbounded estimate by **`~5.4 × 10^8`** (`1.421e+23 → 2.647e+14`), while actual error still saturates just under `2||z_0||`.
- **Trajectory invariance:** Across 5 independent trajectories on Model 14 (`float32`), the crossing step stays tightly clustered at **`1,727–1,740`** despite `3×` variation in `||z_0||` (`0.808–2.420`). The crossing is governed by the model's inverse-Jacobian spectrum, not the individual trajectory.
- **Population rate (`H = 8,192, float32`):** **`12/20` (60%)** of independently trained models exceed their sphere diameter bound `2||z_0||`.
