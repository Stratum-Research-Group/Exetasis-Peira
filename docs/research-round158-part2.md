# Research Round 158 (Part 2) — End-to-End `B=8` Batch Crossover, Wall-Time Predictor & Live Overlay Restoration

Addressing review **`93605ea`** High items `#5`, `#6`, and `#8` (parent commit **`5ca5cef90648421f2c360f67a32f7e1de759e55e`**).

## Artifacts & Verification
- **Script:** `research_round158_part2.py` (SHA-256: `1054be87e8cae267b1fd21f4a719afc9fde883ed3e6835b5cd8f4a8f070b7751`)
- **Results:** `runs_v3/research_round158_part2/results.json` (SHA-256: `2c434f0cb1f168898677fbfbeb75559e9331157b40c4156e0c9dfba4ffe69de6`)
- **Manifest check:** `sha256sum -c MANIFEST.sha256` -> `results.json: OK`
- **Overall:** `all_ok: true` — `6.57 s` (`OPENBLAS_NUM_THREADS=2`, Linux, `gcc -O3 -mavx512f -mfma`)

## Results Summary

### #5 (High) — End-to-End Batch Crossover (Scan + Top-10 Selection + Exact FP64 Reranking)
| Batch `B` | `FP32` e2e p50 | `AVX-512 INT8` e2e p50 | Winner |
| ---: | ---: | ---: | --- |
| **`4`** | `17.10 ms` | **`11.52 ms`** | **`avx512_int8` (`1.48×`)** |
| **`6`** | `19.89 ms` | **`16.44 ms`** | **`avx512_int8` (`1.21×`)** |
| **`8`** | **`21.83 ms`** | `21.94 ms` | **`fp32_gemm` (exact crossover)** |
| **`10`** | **`25.12 ms`** | `27.79 ms` | **`fp32_gemm`** |
| **`12`** | **`27.04 ms`** | `33.82 ms` | **`fp32_gemm`** |
| **`14`** | **`30.77 ms`** | `39.50 ms` | **`fp32_gemm`** |
| **`16`** | **`30.11 ms`** | `43.98 ms` | **`fp32_gemm`** |

### #6 (High) — Predicting Actual Held-Out *Wall-Time* Slowest Decile (`500` Real Queries)
- While local density near rank `k` predicts *candidate count* strongly (`rho = 0.985` in Round 157), against **in-RAM actual wall-time latency** Spearman is **`rho = 0.3051`**, slowest-decile FNR **`0.720`** (fixed scan time + OS jitter dominate in-RAM rerank variance).

### #8 (High) — Controlled Memory Restoration (`λ = 0.9`) via Live Delta Overlay + Merge
- **`retain_recall = 0.995`**, **`restore_recall = 0.960`**, **`merge_parity_ok = true`**.
