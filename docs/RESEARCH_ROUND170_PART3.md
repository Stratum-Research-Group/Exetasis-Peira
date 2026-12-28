# Research Round 170 Part 3 — Permission-Filtered Fused AVX-512F vs AVX2+FMA vs FP32 (`#7`)

**Review commit addressed:** `15f1260` (High item #7 — permission-filtered fused retrieval)
**Base commit:** `a336cf47c2b8e54e021ab058ad453e67f7e45fa7`
**Worker:** `round170_worker.py` (`rerank_eligible_only_v170`)
**Embeddings:** cached real FiQA+TREC-COVID MiniLM (`50,000 × 384`, `300` randomized 3-way queries per regime)

## Results — `research_round170_part3.py` (`runs_v3/research_round170_part3/results.json`)
| Regime | Eligible Docs | FP32 p50/p99 (ms) | AVX2 p50/p99 (ms) | **AVX-512F p50/p99 (ms)** | Exact Top-10 | Unauthorized |
| --- | ---: | ---: | ---: | ---: | :---: | :---: |
| `elig_100pct` | `50,000` | `20.627 / 24.228` | `2.063 / 2.732` | **`1.806 / 2.668`** | `300/300` | **`0`** |
| `elig_50pct` | `24,832` | `9.620 / 12.749` | `2.126 / 3.087` | **`1.868 / 2.523`** | `300/300` | **`0`** |
| `elig_10pct` | `5,065` | `1.334 / 2.212` | `0.544 / 1.102` | **`0.441 / 0.972`** | `300/300` | **`0`** |

*Note:* `FP32` time includes `X[elig_ids]` masked row gather (the true cost of per-query permission filtering without fused masking). Fused `AVX-512F INT8` + `rerank_eligible_only_v170` beats both `AVX2` and masked `FP32` across all three regimes with **`0` unauthorized results**.
