# Round 19 Research Verification: **`+11.4 pp` Block-32 Cosine `INT4` (`100.0%` at `k = 16`)**, Real Repo Doc Retrieval, **`9.0×` Less VRAM Tiered GPU+RAM (`0.143 ms`)**, `65,536`-Step Residual-Adaptive Delta Memory, and Conformal Horizon Transfer

**Repository:** `Stratum-Research-Group/Exetasis-Peira`
**Script:** [`research_round19.py`](../research_round19.py)
**Artifact:** [`runs_v3/research_round19/results.json`](../runs_v3/research_round19/results.json) (`dcfa39226053aaabf9d1970c3dce157f3ab5cc76fb835c3fb3f28fd565891574`)
**Executed at commit:** `2e261a01fbb85378fb4261f929c241834f9767a3`

---

## Q1. Cosine-Normalized `INT4` Retrieval (`1,000` Queries, `N = 16,384, d = 384`)

| Method | `k = 1` | `k = 4` | `k = 8` | **`k = 16`** | `k = 32` | `k = 64` | `k = 128` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `int4_l2_global` | `0.609` | `0.910` | `0.970` | `0.996` | `1.000` | `1.000` | `1.000` |
| `int4_cosine_global` | `0.671` | `0.950` | `0.992` | `0.999` | `1.000` | `1.000` | `1.000` |
| `int4_cosine_pervec` | `0.654` | `0.929` | `0.987` | `0.998` | `1.000` | `1.000` | `1.000` |
| **`int4_cosine_block32`** | **`0.723`** (`+11.4 pp`) | **`0.965`** | **`0.995`** | **`1.000`** | `1.000` | `1.000` | `1.000` |
| `int8_cosine_pervec` | `0.982` | `1.000` | `1.000` | `1.000` | `1.000` | `1.000` | `1.000` |
| `fp16_cosine` | `0.996` | `1.000` | `1.000` | `1.000` | `1.000` | `1.000` | `1.000` |

Replacing L2 with cosine normalization boosts global `INT4` `r@1` from **`0.609 → 0.671` (`+6.2 pp`)**, and **block-32 cosine `INT4`** lifts it to **`0.723` (`+11.4 pp`)** while hitting **`100.0%` exact recall over `1,000` queries at `k = 16`**.

---

## Q2. Two-Stage `INT4 → FP32` Retrieval on Real Repo Scientific Docs (`docs/*.md`, TF-IDF + SVD)

**`6 / 6` (`100.0%`) exact `FP32` top-1 agreement** at `k = 16`:

| Query Type | Top-1 Agree vs `FP32` | Cosine Sim | Matched Source |
|---|---:|---:|---|
| `exact_term` | **`True`** | `0.706` | `research-round13.md` |
| `paraphrase` | **`True`** | `0.549` | `research-round10.md` |
| `hypothesis` | **`True`** | `0.427` | `research-round11.md` |
| `rare_concept` | **`True`** | `0.682` | `research-round14.md` |
| `physics_core` | **`True`** | `0.458` | `paper.md` |
| `absent_query` | **`True`** | `0.924` | `research-questions.md` *(note: high TF-IDF cosine reflects shared domain tokens; dense neural encoders are needed for abstention)* |

---

## Q3. Tiered Storage Benchmark (`N = 65,536, d = 384, k = 16` Rerank)

| Storage Tier | Median Latency | P95 Latency | **Resident GPU VRAM** | `r@1` |
|---|---:|---:|---:|---:|
| `tier1_gpu_gpu` (`INT4` GPU + `FP32` GPU) | `0.148 ms` | `0.229 ms` | `113.2 MB` | **`1.00`** |
| **`tier2_gpu_ram` (`INT4` GPU + `FP32` RAM)** | **`0.143 ms`** | `0.239 ms` | **`12.6 MB` (`9.0× ↓`)** | **`1.00`** |
| **`tier3_gpu_nvme_warm` (`INT4` GPU + `FP32` memmap)** | **`0.245 ms`** | `0.284 ms` | **`12.6 MB` (`9.0× ↓`)** | **`1.00`** |
| `tier4_network` | `not_measured` | — | — | — |

Keeping only the packed `INT4` index in GPU VRAM (**`9.0×` VRAM reduction: `12.6 MB` vs `113.2 MB`**) with `FP32` vectors in system RAM incurs **zero median latency penalty** (`0.143 ms` vs `0.148 ms`) and maintains **`r@1 = 1.00`**.

---

## Q4. Sequential Delta Memory Adaptivity Across `65,536` Steps (Sign Flips at `16k` & `32k`)

| Step `t` | Sign | Original Decay `1/(1+t/D)` | LR Floor `0.02` | **Residual-Adaptive LR** |
|---:|---:|---:|---:|---:|
| `16,384` *(pre-flip 1)* | `+1` | `0.001` | `0.000` | `0.001` |
| **`17,408` *(+1,024 post-flip 1)*** | `-1` | `1.970` | `1.423` | **`0.227` (`8.68× ↓`)** |
| **`32,768` *(pre-flip 2)*** | `-1` | `0.399` | `0.045` | **`0.001` (`399× ↓`)** |
| **`33,792` *(+1,024 post-flip 2)*** | `+1` | `1.329` | `1.124` | **`0.196` (`6.78× ↓`)** |
| `65,536` | `+1` | `0.082` | `0.001` | **`0.000`** |

Residual-adaptive learning rate (`clamp(0.01 + 0.08 ||e_t||, 0.01, 0.25)`) keeps the sequential delta memory agile after `65,536` observations, cutting post-flip recovery error by **`6.8×–8.7×`** vs original decay while converging to **`0.000`** at `65,536`.

---

## Q5. Zero-Shot Horizon Transfer of Split Conformal Calibration (`20` Models: `H = 512 → 2k → 8k`)

Calibrated strictly at `H = 512` (`mu_fit = -0.446`), transferred zero-shot to longer horizons:

| Target Horizon `H` | Coverage (from `H=512` cal) | Mean `log10(act/pred)` | Std `log10(act/pred)` |
|---:|---:|---:|---:|
| `512` *(in-horizon)* | **`100.0%`** | `-0.355` | `0.097` |
| `2,048` *(`4×`)* | **`100.0%`** | `-0.631` | `0.193` |
| **`8,192` *(`16×`)*** | `71.4%` | `-4.088` | **`7.577`** |

A `T = 512` conformal calibration transfers cleanly across a `4×` horizon (`2,048`: `100%`), but **breaks down at `16×` (`8,192`: `71.4%`)** as per-model instability variance widens (`std: 0.097 → 0.193 → 7.577`) — demonstrating the need for horizon-specific recalibration.
