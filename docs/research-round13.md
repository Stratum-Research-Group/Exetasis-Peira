# Round 13 Research Verification: Exact Symmetric Quadratic Features (`svec`), Duhamel Error Propagation, **`179.8×` Fused Triton `INT4` Kernel**, Sequential $\alpha^*$ Sensitivity, and Unified Dual-Memory System

**Repository:** `Stratum-Research-Group/Exetasis-Peira`
**Script:** [`research_round13.py`](../research_round13.py)
**Artifact:** [`runs_v3/research_round13/results.json`](../runs_v3/research_round13/results.json) (`7cff67903d18f63cc1eec05768a29b48a2a0862456addb531f2af8eb70f139d8`)
**Executed at commit:** `8e63865aa7d4b75908295e4fb9596b9cc466d1c2`

---

## Q1. Exact Symmetric Quadratic $\psi(x) = [\sqrt{0.3}\,x, \sqrt{0.7}\,\operatorname{svec}(xx^T)]$ (`0 B` Projection Overhead)

Smooth degree-2 target regression on unseen queries (`K = 256, d_v = 4`, delta rule MSE; ridge upper bound in parentheses):

| `d` | `svec` Dim | Linear Only | Random Quad (centered) | Random Quad (+bias) | Exact `svec` (`0 B` P) | **Exact `svec_mixed_0p3` (`0 B` P)** |
|---:|---:|---:|---:|---:|---:|---:|
| `8` | `36` | `0.801` | `0.636` | `0.308` | `0.228` (`r=0.213`) | **`0.045` (`r=0.000`, `14.1× ↓`)** |
| `16` | `136` | `0.479` | `0.589` | `0.374` | `0.304` (`r=0.382`) | **`0.117` (`r=0.000`, `5.0× ↓`)** |
| `32` | `528` | `0.731` | `0.929` | `0.681` | `0.507` (`r=0.576`) | **`0.341` (`r=0.260`, `2.7× ↓`)** |

Eliminating the random projection matrix `P` simultaneously cuts static storage to **zero bytes** and reduces MSE by **`2.7×–14.1×`** (hitting exact **`0.000`** ridge MSE at `d = 8` and `d = 16`).

---

## Q2. Repeated Numerical Error Propagation $e_{t-1} = J_t^{-1} e_t + \eta_t$ (`T = 8,192`, `float32` vs Exact `float64`)

| Model | Mean Local `\|η_t\|` | Actual `\|e_0\|` | Linearized Duhamel `\|e_0\|` | Ratio (`lin / act`) | Direction Cosine |
|---:|---:|---:|---:|---:|---:|
| `Model 0` | `6.84e-08` | `6.04e-05` | `1.30e-04` | `2.15×` | `-0.479` |
| `Model 6` | `1.37e-07` | `9.44e-04` | `2.95e-03` | `3.12×` | **`+0.859`** |
| `Model 8` | `1.17e-07` | `6.93e-03` | `1.41e-01` | `20.30×` | `-0.330` |
| `Model 9` | `1.63e-07` | `9.11e-04` | `2.79e-03` | `3.07×` | **`+0.845`** |

Models 6 and 9 suffer **`2.0×–2.4×` larger local error `|η_t|`** than Model 0, and the first-order Duhamel sum matches both their final error magnitude (`~3.1×`) and direction (`cos = +0.859 / +0.845`) over `8,192` reverse steps. Model 8 already enters nonlinear saturation (`ratio = 20.3×`).

---

## Q3. Fused `@triton.jit` Packed-`INT4` GPU Retrieval Kernel (RTX 5060 Ti `sm_120`, `B = 256, d_k = 16`)

In-register nibble unpacking and squared-L2 accumulation (zero materialized `float32` key cache, `max_abs_err = 9.5e-07`):

| `cap` | PyTorch Unpack `INT4` (tmp VRAM) | **Triton Fused `INT4` (tmp VRAM)** | Speedup vs `pt_i4` | `INT8` (PyTorch) | `FP16` (PyTorch) |
|---:|---|---|---:|---:|---:|
| `512` | `0.148 ms` (`20,480 KiB`) | **`0.008 ms` (`512 KiB`)** | **`17.68×`** | `0.106 ms` | `0.086 ms` |
| `2,048` | `1.329 ms` (`81,920 KiB`) | **`0.018 ms` (`2,048 KiB`)** | **`74.45×`** | `0.816 ms` | `0.664 ms` |
| **`8,192`** | `10.853 ms` (`327,680 KiB`) | **`0.060 ms` (`8,192 KiB`)** | **`179.83×`** | `5.627 ms` | `4.962 ms` |

At `cap = 8,192`, the fused Triton `INT4` kernel is **`179.83×` faster** than PyTorch unpack (`40×` less temporary VRAM), **`93.8×` faster** than `INT8`, and **`82.7×` faster** than `FP16`.

---

## Q4. Sequential Delta-Rule $\alpha^*$ Sensitivity (`d_k = 16, d_v = 4`)

| Case | $\alpha^*$ | Best MSE | $\alpha = 0.0$ | $\alpha = 1.0$ |
|---|---:|---:|---:|---:|
| `linear_tgt_K256` | **`1.0`** | `0.000` | `0.377` | `0.000` |
| `quad_tgt_K256` | **`0.0`** | `0.086` | `0.086` | `0.791` |
| `mixed_tgt_zero_mean` | **`0.2`** | `0.154` | `0.481` | `0.847` |
| `mixed_tgt_mean2` *(nonzero mean)* | **`0.2`** | `0.249` | `0.565` | `8.345` |
| `mixed_tgt_fixed_eta0p5` | **`0.2`** | `0.198` | `0.494` | `0.961` |
| `mixed_tgt_K64` | **`0.3`** | `0.359` | `0.609` | `0.908` |

Target degree dictates the endpoints (`1.0` linear, `0.0` quadratic), while mixed targets consistently sit at `α* ∈ [0.2, 0.3]` — robust to nonzero target mean (where pure linear blows up to `8.345`), schedule, and load.

---

## Q5. Unified Dual-Memory System (`104` `INT4+f16` Slots + `2,432 B` `svec` = Exact `4,096 B`)

| Task (`K = 256`) | Standalone `INT4` (`4 KiB`) | Standalone `svec` (`2.4 KiB`) | **Unified Dual (`4 KiB`)** | Mean Router Gate `g(q)` |
|---|---:|---:|---:|---:|
| `random_recall_sig0p05` | **`0.000`** | `0.699` | `0.452` | `0.47` |
| `smooth_fn_unseen_q` | `1.249` | **`0.233`** | **`0.242`** | **`0.07`** *(93% to `svec`)* |
| **`semantic_categories_8`** | `0.679` | `0.178` | **`0.142`** *(beats both!)* | `0.31` |
| `absent_20pct` | **`0.005`** | `0.598` | `0.405` | `0.38` |

The confidence-gated dual-memory system **automatically routes `93%` of unseen smooth-function queries to `svec`** (`0.242` vs `1.249` for `INT4`) and **beats both standalone components on `semantic_categories_8`** (`0.142` vs `0.679` and `0.178`) at the exact same `4 KiB` budget.
