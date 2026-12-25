# Round 18 Research Verification: **`100%` Recall@1 Two-Stage `INT4 → FP32` Retrieval (`N = 262,144`, `8×` Smaller, `9.0×` Faster Stage-1)**, Monotonic `65,536`-Step Delta Rule, Physically Packed Budgets, Local Forgetting (`11.4×` Rare-Category Win), and 50-Model Exact Split Conformal

**Repository:** `Stratum-Research-Group/Exetasis-Peira`
**Script:** [`research_round18.py`](../research_round18.py)
**Artifact:** [`runs_v3/research_round18/results.json`](../runs_v3/research_round18/results.json) (`0b64aa2490841f756c950ab8531bc94ec4fd04a877e1a5c07674e31aa20f9878`)
**Executed at commit:** `e22b5ff167f9878983ed090cf9cac3291faae405`

---

## Q3. Two-Stage `INT4` Candidate Retrieval + Exact `FP32` Reranking (`d = 384`, RTX 5060 Ti)

Exact `int32` fused `@triton.jit` packed-`INT4` Stage-1 scan (`8×` smaller GPU index) → `topk(k)` → exact `FP32` Stage-2 rerank:

| `N` | `INT4` / `FP32` Bytes | Stage-1 `INT4` (ms) | Brute-Force `FP32` (ms/q) | Stage-1 Speedup | `r@1` (`k=1`) | **`r@1` (`k=16`)** | `r@1` (`k=64`) |
|---:|---|---:|---:|---:|---:|---:|---:|
| `4,096` | `0.8` / `6.3 MB` (`8×`) | **`0.008 ms`** | `0.352 ms` | **`44.0×`** | `0.38` | **`1.00`** | **`1.00`** |
| `16,384` | `3.1` / `25.2 MB` (`8×`) | **`0.014 ms`** | `0.154 ms` | **`11.0×`** | `0.50` | **`1.00`** | **`1.00`** |
| `65,536` | `12.6` / `100.7 MB` (`8×`) | **`0.042 ms`** | `0.414 ms` | **`9.9×`** | `0.66` | **`1.00`** | **`1.00`** |
| **`262,144`** | **`50.3` / `402.7 MB` (`8×`)** | **`0.158 ms`** | `1.427 ms` | **`9.0×`** | `0.59` | **`1.00`** | **`1.00`** |

At **`k = 16`**, two-stage `INT4 → FP32` reranking achieves **`100.0%` exact Top-1 `FP32` agreement across all four database sizes up to `262,144` records**, cutting resident GPU index memory by **`8×`** (`50.3 MB` vs `402.7 MB`) and Stage-1 scan latency by **`9.0×–44.0×`**.

---

## Q1. Sequential Delta Rule vs Scaled Outer-Product Through `L = 65,536` (`cap = 64`)

Identical mathematical update ($\eta_t = 1/(1 + t/D)$) at every horizon:

| `L` | **`seq_delta` Mean (sm / cat)** | `scaled_outer` Mean (sm) | Improvement |
|---:|---|---|---:|
| `256` | **`0.675`** (`0.858 / 0.492`) | `1.761` (`1.582`) | `2.61× ↓` |
| `512` | **`0.593`** (`0.799 / 0.386`) | `2.304` (`1.999`) | `3.89× ↓` |
| `1,024` | **`0.491`** (`0.695 / 0.287`) | `2.640` (`2.297`) | `5.38× ↓` |
| `4,096` | **`0.434`** (`0.539 / 0.329`) | `3.159` (`2.699`) | `7.28× ↓` |
| `16,384` | **`0.428`** (`0.509 / 0.346`) | `3.580` (`2.758`) | `8.36× ↓` |
| **`65,536`** | **`0.399`** (`0.469 / 0.330`) | `3.422` (`2.880`) | **`8.58× ↓`** |

The sequential delta rule **completely eliminates** Round 17's outer-product spike and **improves monotonically all the way through `L = 65,536`**.

---

## Q2. Physically Packed `INT4 + FP16` Equal-Budget Sweep (`2–64 KiB`, `L = 512`, Smooth Target)

| Budget | `cache_only` (actual B, `cap`) | **`dual_int4_svec`** (`svec = 2,432 B` + `INT4+f16`) |
|---:|---|---|
| `2,048 B` | `0.691` (`2,048 B, c=128`) | `UNAVAILABLE` (`2,432 B > 2,048 B`) |
| **`4,096 B`** | `0.643` (`4,096 B, c=256`) | **`0.124`** (`c=104`, **`5.19× ↓`**) |
| **`8,192 B`** | `0.618` (`8,192 B, c=512`) | **`0.125`** (`c=360`, **`4.94× ↓`**) |
| `16,384 B` | `0.618` (`8,192 B, c=512`) | **`0.125`** (`c=512`) |
| `65,536 B` | `0.618` (`8,192 B, c=512`) | **`0.125`** (`c=512`) |

---

## Q4. Identical Decay Equation — Global vs Local Per-Prototype

| Scenario | Global (target / unaffected) | **Local Per-Prototype (target / unaffected)** |
|---|---|---|
| `multi_flip_3of8` | `0.034` / `0.082` | `0.092` / **`0.072`** |
| **`rare_category`** | `2.199` / `0.075` | **`0.193` (`11.4× ↓`)** / **`0.019` (`3.95× ↓`)** |
| **`noisy_correction`** | `0.293` / `0.315` | **`0.103` (`2.84× ↓`)** / **`0.040` (`7.88× ↓`)** |
| `recurring_ABA` | `0.071` / `0.085` | `0.114` / **`0.039` (`2.18× ↓`)** |

---

## Q5. Finite-Sample Exact Split Conformal Prediction (`50` Models: `15` Fit / `20` Cal / `15` Test, `T = 512`)

Zero silent rank clamping (`rank = ceil((n_cal + 1) * level) <= 20` verified at all three levels):

| Nominal Level | Exact Rank | Half-Width (`log10`) | Held-Out Test Coverage (`n = 15`) |
|---:|---:|---:|---:|
| `80%` | `17 / 20` | `±0.469 dec` | **`93.3%` (`14/15`)** |
| `90%` | `19 / 20` | `±0.528 dec` | **`93.3%` (`14/15`)** |
| `95%` | `20 / 20` | `±0.574 dec` | **`93.3%` (`14/15`)** |
