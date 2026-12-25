# Round 17 Research Verification: Distance-Gated Density Routing, Equal-Budget Sweep, Realistic LLM Embedding Dimensions (`d = 64..1,536`), Per-Prototype Forgetting, and Split Conformal Calibration

**Repository:** `Stratum-Research-Group/Exetasis-Peira`
**Script:** [`research_round17.py`](../research_round17.py)
**Artifact:** [`runs_v3/research_round17/results.json`](../runs_v3/research_round17/results.json) (`929aa1cc0e8549f5e9346bc00050d93a76ca6a39bc9e59a31415c26868b53e4f`)
**Executed at commit:** `26cb7f6dec9a51246215a2ffce824a3114b33956`

---

## Q3. Realistic LLM Embedding Dimensions (`d = 64..1,536`, `cap = 4,096`, `B = 64`)

Chunked `BLOCK_D` general-dimension fused `@triton.jit` packed-`INT4` and `INT8` kernels vs `cuBLAS FP16` dot-product retrieval (RTX 5060 Ti `sm_120`):

| `d` | **Triton `INT4` (ms, GB/s, r@1)** | Triton `INT8` (ms, GB/s) | `cuBLAS FP16` (ms) | `INT4` vs `FP16` |
|---:|---|---|---:|---:|
| `64` | `0.064 ms` (`131.1 GB/s`, `r@1=0.61`) | **`0.063 ms`** (`265.1 GB/s`) | `0.103 ms` | **`1.61×` faster** |
| `128` | **`0.108 ms`** (`154.7 GB/s`, `r@1=0.61`) | `0.127 ms` (`263.8 GB/s`) | `0.190 ms` | **`1.76×` faster** |
| `256` | **`0.195 ms`** (`172.0 GB/s`, `r@1=0.62`) | `0.217 ms` (`309.2 GB/s`) | `0.349 ms` | **`1.79×` faster** |
| `384` | **`0.277 ms`** (`182.0 GB/s`, `r@1=0.59`) | `0.311 ms` (`324.1 GB/s`) | `0.526 ms` | **`1.90×` faster** |
| `768` | **`0.538 ms`** (`187.0 GB/s`, `r@1=0.56`) | `0.701 ms` (`287.2 GB/s`) | `1.007 ms` | **`1.87×` faster** |
| **`1,024`** | **`0.687 ms`** (`195.3 GB/s`, `r@1=0.52`) | `1.087 ms` (`246.9 GB/s`) | `1.328 ms` | **`1.93×` faster** |
| `1,536` | **`1.366 ms`** (`147.4 GB/s`, `r@1=0.66`) | `1.683 ms` (`239.2 GB/s`) | `1.980 ms` | **`1.45×` faster** |

Fused packed-`INT4` beats **both** fused `INT8` and `cuBLAS FP16` at every embedding dimension `d ≥ 128` (peaking at **`1.93×` faster than `FP16`** and **`1.58×` faster than `INT8`** at `d = 1,024`).

---

## Q1. Absolute-Distance Confidence Gate $g_D = \sigma((\delta - d_{\min})/s)$ (`cap = 64`)

| `L` | Eviction | Round 16 Density | **Distance-Gated Density** | `nn + svec` (`2nn`) | Uniform Blend |
|---:|---:|---:|---:|---:|---:|
| `256` | `75.0%` | `0.678` | **`0.522`** (`1.30× ↓`) | `0.534` | `0.596` |
| `512` | `87.5%` | `0.688` | **`0.542`** (`1.27× ↓`) | `0.552` | `0.605` |
| `1,024` | `93.8%` | **`1.080`** | `2.546` | `3.536` | `1.388` |
| `4,096` | `98.4%` | **`1.188`** | `3.087` | `4.097` | `1.504` |

The distance gate cleanly resolves Round 16's eviction drop at `L = 256` and `L = 512` (beating both `r16` and `2nn`). At `L = 1,024–4,096`, the overloaded outer-product `svec` fallback dominates the error when routed to (`2.55–4.10`).

---

## Q2. Equal Total Storage Budget Sweep (`2–64 KiB`, `L = 512`)

| Total Budget | Soft `INT4` Cache Only (`cap`) | Dual `INT4 + svec` (`cap` + `2,432 B`) |
|---:|---:|---:|
| `2,048 B` | `0.592` (`c=128`) | `0.592` (`c=0`) |
| `4,096 B` | **`0.450`** (`c=256`) | `0.469` (`c=104`) |
| `8,192 B` | **`0.243`** (`c=512`) | `0.284` (`c=360`) |
| **`16,384 B`** | `0.243` (`c=512`) | **`0.206`** (`c=512`) |
| **`65,536 B`** | `0.243` (`c=512`) | **`0.206`** (`c=512`) |

At `4–8 KiB`, extra `INT4` cache capacity wins; once the budget reaches `16 KiB` (full sequence retention), adding the `2,432 B` `svec` component wins (`0.206` vs `0.243`).

---

## Q4. Prototype-Specific Adaptive Forgetting (Category 0 Flips at `t = 128`, Categories 1–7 Stationary)

| Policy | Changed Cat MSE | **Unaffected Cats MSE** |
|---|---:|---:|
| `no_forgetting` | `0.911` | **`0.113`** *(lower bound)* |
| `global_fixed_0p985` | **`0.258`** | `0.177` (`+57%` collateral) |
| `global_residual_adaptive` | `0.264` | `0.237` (`+110%` collateral) |
| **`per_prototype_adaptive`** | `0.272` (`3.35× ↓`) | **`0.117`** (`+3.5%` collateral!) |

Decaying **only** the disagreeing prototype adapts to the flipped category (`0.911 → 0.272`) while cutting collateral forgetting on stationary categories by **`2.03×`** vs global residual decay (`0.237 → 0.117`).

---

## Q5. Split Conformal & Log-Normal Calibration (3-Way Model-Level Split: `fit:0..7 / cal:8..13 / test:14..19`)

Computed directly from the committed Round 16 20-model artifact (`26cb7f6`):

| Method | Nominal | Interval Width (`log10`) | Held-Out Test Coverage |
|---|---:|---:|---:|
| **`split_conformal_90`** | `90%` | **`±0.338 dec`** *(tightest)* | **`83.3%` (`5/6`)** |
| `log_normal_90` | `90%` | `±0.342 dec` | `83.3%` (`5/6`) |
| `empirical_pct_90` | `90%` | `[-0.678, -0.085]` | `83.3%` (`5/6`) |
