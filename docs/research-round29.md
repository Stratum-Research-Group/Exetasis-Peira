# Research Round 29 — Uncertainty-Triggered Checkpointing, `2,922 QPS` Tensor-Core 10M Retrieval (`16.89×` Speedup!), Radial Huber Invariance, & Exact PCA Subspace Discovery

- **Script:** `research_round29.py`
- **Base Commit:** `b331d1fda6727d9c23651541c1b4747f2931ce66`
- **Artifact:** `runs_v3/research_round29/results.json`
- **Results SHA-256:** `1b832d88b355862b4b11e2b7121ae1f03c22bffde871adc3f7c620852c3d096b`
- **Runtime:** `64.98 s` (RTX 5060 Ti `sm_120`, `torch 2.15.0+cu132`, `triton 3.9.0`)

---

## Executive Summary

| Question | Key Finding | Verdict |
|---|---|---|
| **Q1** Uncertainty-triggered checkpointing (`H = 16,384, f32`) | `no_checkpoint` & **`residual_1e_5`**: `0` ckpts, **`e0 = 2.405, cos = -0.122`** (local residual is blind to chaotic drift!). **`uncertainty_1e_2`**: **`4` ckpts (`192 B`)**, **`e0 = 7.928e-03, cos = 0.999988`** (`3.3×` lower error than `fixed_4096` `2.608e-02`, `15.75×` fewer ckpts than `fixed_256`). | Uncertainty trigger saves trajectory with `192 B` where residual trigger completely fails. |
| **Q2** Autonomous covariance early-warning (`6` models, `H = 2k..16k, f32`) | `RMSE = 0.4998`, `bias = +0.0947`, `f5 = 83.3%`, `f10 = 91.7%`; **false reassurance rate = `25.0%` (`2/8`)**. | Useful warning signal; safety-factor margin required to eliminate `25%` false reassurance. |
| **Q3** Coalesced **FP16 Tensor Core tiled Triton kernel** (`N = 10,000,000, d = 384, batch = 64`) | `r27_ref`: **`173.0 QPS` (`369.97 ms`)**. **`tiled_fp16_tc BQ=64`**: **`2,922.0 QPS` (`21.90 ms`) — `16.89×` speedup**, **`max_diff = 2.980e-08`**, **`top-32 overlap = 1.0000`**. | Shatters the `160 QPS` target by **`18.27×`** with exact `top-32` equivalence. |
| **Q4** Cumulative verifier w/ explanations (`1,000` unique cases) | **`1,000 / 1,000` (`100.00%`)**: `supported 250/250`, `contradicted 250/250`, `different_context 250/250`, `insufficient 250/250`. | Complete interval containment & unit-conversion accuracy. |
| **Q5** Radial Huber invariance (**5A**) & autonomous residual-PCA discovery (**5B**) | **5A:** `coord_max_drift = 5.985e-03` vs **`radial_max_drift = 8.941e-08`** (**`66,940×` more invariant**). **5B:** **`PCA_overlap = 1.0000`** vs `coord_overlap = 0.4843` across 10 seeds. | Exact rotational invariance & exact autonomous subspace discovery confirmed. |

---

## Q1 — Uncertainty-Triggered Checkpointing (`D = 12, H = 16,384, float32`)

| Strategy | Checkpoints | Storage (B) | Final `e0` | Cosine Sim |
|---|---:|---:|---:|---:|
| `no_checkpoint` | 0 | 0 | `2.405e+00` | `-0.122284` |
| `residual_1e_5` | 0 | 0 | `2.405e+00` | `-0.122284` |
| `fixed_4096` | 3 | 144 | `2.608e-02` | `0.999868` |
| **`uncertainty_1e_2`** | **4** | **192** | **`7.928e-03`** | **`0.999988`** |
| `combined` | 4 | 192 | `7.928e-03` | `0.999988` |
| `fixed_1024` | 15 | 720 | `4.988e-06` | `1.000000` |
| `fixed_256` | 63 | 3,024 | `2.215e-06` | `1.000000` |

---

## Q2 — Autonomous Covariance Early-Warning Accuracy (`6` Models, `H = 2k..16k, float32`)

`log10-RMSE = 0.4998`, `signed bias = +0.0947`, `f5 = 83.3%`, `f10 = 91.7%`, `TP = 6`, `FN (false reassurance) = 2` (`25.0%`), `FP = 1`, `TN = 15`.

---

## Q3 — Coalesced FP16 Tensor Core Tiled Triton Kernel (`N = 10,000,000, d = 384, batch = 64`)

Pre-transposed contiguous query halves `q_lo_T, q_hi_T` `(d/2, M)` in `FP16` with `tl.dot(..., out_dtype=tl.float32)` reading each packed `2.18 GB` database tile once per `BLOCK_Q` queries:

| Kernel | Batch Med (ms) | **QPS** | Speedup vs R27 | `max_abs_diff` | `top-32` Overlap |
|---|---:|---:|---:|---:|---:|
| `r27_ref` (non-tiled) | 369.97 | 173.0 | `1.00×` | 0.0 | `1.0000` |
| `tiled_fp16_tc` (`BQ = 16`) | 34.30 | 1,865.7 | `10.79×` | `2.980e-08` | `1.0000` |
| `tiled_fp16_tc` (`BQ = 32`) | 26.83 | 2,385.3 | `13.79×` | `2.980e-08` | `1.0000` |
| **`tiled_fp16_tc` (`BQ = 64`)** | **21.90** | **2,922.0** | **`16.89×`** | **`2.980e-08`** | **`1.0000`** |

---

## Q4 — Cumulative Verifier w/ Explanations (`1,000` Unique Cases)

`1,000 / 1,000` (`100.00%`): `supported: 250/250`, `contradicted: 250/250`, `different_context: 250/250`, `insufficient: 250/250`.

---

## Q5 — Radial Huber Invariance & Autonomous Residual-PCA Discovery

- **5A (50 random `O(4)` rotations):** `coord_huber_max_rot_drift = 5.985e-03`, **`radial_huber_max_rot_drift = 8.941e-08`** (`66,940×` more invariant).
- **5B (10 seeds, EMA residual covariance PCA):** **`PCA_overlap = 1.0000`** vs `coord_overlap = 0.4843`.
