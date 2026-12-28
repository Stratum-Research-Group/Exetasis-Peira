# Research Round 169 Part 3 — Randomized 3-Way Paired FP32 vs Tiled INT8 vs Fused AVX-512F (`#7`)

**Review commit addressed:** `0b3053e` (High item #7 — actual fused AVX hardware comparison)
**Base commit:** `cbd5861e0108b4546b56dc17c9a30e6d2eeacb43`
**Embeddings:** cached real FiQA+TREC-COVID MiniLM (`50,000 × 384`, `1,000` queries)

## Results — `research_round169_part3.py` (`runs_v3/research_round169_part3/results.json`)
| Method | p50 (ms) | p95 (ms) | p99 (ms) | Exact Top-10 | Payload |
| --- | ---: | ---: | ---: | :---: | ---: |
| `resident_fp32` | `3.645` | `4.197` | `4.670` | baseline | `73.24 MB` |
| `tiled_numpy_int8` | `23.052` | `30.190` | `35.384` | `1000/1000` | `18.69 MB` (+ exact rerank) |
| **`fused_avx512_int8`** | **`1.523`** | **`1.942`** | **`2.244`** | **`1000/1000`** | **`18.69 MB` (+ exact rerank)** |

- **Paired bootstrap 95% p99 diff CI (`AVX-512F − FP32`):** **`[-2.831, -2.196] ms`** (strictly faster at every percentile: **`2.39×` faster median**, **`2.08×` faster p99** than resident FP32, **`15.1×` faster median** than tiled NumPy INT8).
