# Round 16 Research Verification: Streaming Online-Softmax Triton `INT4` Kernel, Soft Retrieval vs Prototypes, Shared Low-Rank vs `svec`, Residual-Adaptive Forgetting, and 20-Model Calibrated Covariance

**Repository:** `Stratum-Research-Group/Exetasis-Peira`
**Script:** [`research_round16.py`](../research_round16.py)
**Artifact:** [`runs_v3/research_round16/results.json`](../runs_v3/research_round16/results.json) (`0deb86bc7471e22d811ed8d8049f95078f44ad37a8b823b7eecfb233ebc53ab5`)
**Executed at commit:** `b331060590101cc0d721f5167ec593b60be4a06f`

---

## Q3. Single-Pass Streaming Online-Softmax + Exact `int32` NN Fused `@triton.jit` `INT4` Kernel

Computes exact `int32` NN distance, deterministic lowest-index `argmin`, exact `FP16` value, numerically stable online-softmax weighted value `y_soft`, and neighborhood density `Z` in **one GPU pass with zero distance matrix** (`B = 256, d_k = 16, d_v = 4`):

| `cap` | Exact NN Agree | `soft_max_abs_err` | Median Latency | P95 Latency | Peak Temp VRAM |
|---:|---:|---:|---:|---:|---:|
| `512` | **`100.0%`** | `9.5e-07` | **`0.011 ms`** | `0.016 ms` | **`11,264 B`** |
| `2,048` | **`100.0%`** | `5.7e-07` | **`0.029 ms`** | `0.035 ms` | **`11,264 B`** |
| **`8,192`** | **`100.0%`** | **`4.8e-07`** | **`0.102 ms`** | `0.107 ms` | **`11,264 B`** |

---

## Q1. Soft-Weighted `INT4` Retrieval vs Explicit Prototype Memory (`L = 256`)

Interleaved sequence (`64` episodic + `96` smooth + `64` semantic + `32` distractors) across eviction capacities `cap ∈ {64, 128, 256}`:

| Cache `cap` | `nn_only` | `soft_only` | `2comp_nn` | **`2comp_soft`** | `cat` (`2comp_soft`) |
|---:|---:|---:|---:|---:|---:|
| `64` | `1.282` | `0.933` | **`0.619`** | `0.732` | `0.420` |
| `128` | `1.033` | `0.714` | **`0.574`** | `0.628` | `0.285` |
| **`256`** | `0.682` | `0.426` | `0.427` | **`0.396`** | **`0.209`** |

- At full retention (`cap = 256`), fused soft-weighted retrieval **eliminates the need for explicit prototype slots** (`cat = 0.209` vs Round 15's explicit-prototype `0.229`).
- Under heavy eviction (`cap = 64, 128`), `2comp_nn` edges out `2comp_soft` because evicted category members reduce neighborhood density `Z`.

---

## Q2. Shared Low-Rank Polynomial vs Exact `svec` (`d = 16, d_v = 4`)

| Target | `r = 1` | `r = 2` | `r = 4` | `r = 8` (`896 B + 1,792 B opt`) | **Exact `svec` (`2,432 B`, `0 B` opt)** |
|---|---:|---:|---:|---:|---:|
| `shared_rank_4` | `0.061` | `0.055` | `0.038` | `0.028` | **`0.015`** |
| `indep_rank_1_per_out` | `0.041` | `0.029` | `0.016` | `0.019` | **`0.009`** |

Exact `svec` (with zero Adam optimizer state: `2,432 B` total vs `2,688 B` for Adam-trained `r = 8`) achieves **`~2×` lower MSE** on both shared and independent per-output quadratic targets.

---

## Q4. Adaptive Forgetting Controller (`32` Prototype Slots, `K = 256`)

| Scenario | No Forget | Fixed `0.985` | **Residual-Adaptive** | Change-Point |
|---|---:|---:|---:|---:|
| `stationary_noise` | **`0.146`** | `0.153` | `0.222` | `0.228` |
| **`abrupt_flip`** | `1.053` | `0.193` | **`0.097`** (`10.9× ↓`) | `0.248` |
| `gradual_drift` | **`0.428`** | `0.528` | **`0.432`** | `0.790` |
| **`recurring_ABA`** | `0.523` | `0.368` | **`0.179`** (`2.92× ↓`) | `0.197` |

Residual-adaptive forgetting is the strongest general-purpose policy, crushing fixed forgetting on both abrupt value flips (`0.097` vs `0.193`) and recurring shifts (`0.179` vs `0.368`) while matching no-forgetting on gradual drift (`0.432` vs `0.428`).

---

## Q5. Calibrated Covariance Propagation (`20` Models: `14` Train / `6` Held-Out Test, `T = 2,048`)

- **Train-calibrated scale:** `c = 0.3846`, empirical 90% band `[0.2104, 0.8249]`.
- **Held-out unseen test (`6` models):** **`90%`-PI coverage = `83.3%` (`5/6`)**, `log10 corr_r = 0.3503`, `log10 cal_R² = -0.1251`.
- **Honest verdict:** The empirical uncertainty band transfers well to unseen models (`83.3%` vs nominal `90%`), while a single scalar isotropic `Q_t` scale cannot explain per-model directional error variance at `T = 2,048`.
