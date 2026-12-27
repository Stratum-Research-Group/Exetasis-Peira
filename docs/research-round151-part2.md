# Research Round 151 (Part 2) — Three Query Regimes, Genuinely Uncapped AVX2 Baseline & Fixed `INT8` Dominance

Addressing review **`6fe34ff`** High items `#3`–`#5` (parent commit **`2920750d30de809268ff4508142d228d491f630d`**). Combined with Round 150 Part 5 (`#6`) and Round 151 Part 1 (`#1`–`#2`), **all six Round 151 items from review `6fe34ff` are complete**.

## Artifacts & Verification
- **Script:** `research_round151_part2.py` (SHA-256: `e06b3de7024a8e2daf67d7dfa32c17e3ff452330f90033b83087fab4f3dff437`)
- **Results:** `runs_v3/research_round151_part2/results.json` (SHA-256: `3e7e2af8d9647abf9a5011d902c3d33bb1b929c290e11ff1362faf7e3d7b62e0`)
- **Manifest check:** `sha256sum -c MANIFEST.sha256` -> `results.json: OK`
- **Overall:** `all_ok: true` — `146.22 s` (`OPENBLAS_NUM_THREADS=2`, Linux `btrfs`, `gcc -O3 -mavx2 -mfma`)

## #3 (High) — Three Query Regimes (`100,000 × 384`, `1,000` Distinct Queries Each)

| Regime | Precision | Mean Cands | Max Cands | p50 / p95 Latency | Seed Hits (Top-5) | Exact Top-1 |
| --- | --- | ---: | ---: | ---: | --- | --- |
| `original` | `int4` | `5.0` | `5` | `4.25 / 5.51 ms` | `1,000 / 1,000` | `1,000 / 1,000` |
| `original` | **`int8`** | **`5.0`** | **`5`** | **`3.69 / 4.56 ms`** | **`1,000 / 1,000`** | **`1,000 / 1,000`** |
| `source_excluded` | `int4` | `3,301.3` | `11,361` | `6.19 / 9.60 ms` | `984 / 1,000` | `1,000 / 1,000` |
| `source_excluded` | **`int8`** | **`5.0`** | **`9`** | **`3.70 / 4.51 ms`** | **`1,000 / 1,000`** | **`1,000 / 1,000`** |
| `independent` | `int4` | `4,928.6` | `11,755` | `7.06 / 10.45 ms` | `979 / 1,000` | `1,000 / 1,000` |
| `independent` | **`int8`** | **`5.0`** | **`10`** | **`3.64 / 4.62 ms`** | **`1,000 / 1,000`** | **`1,000 / 1,000`** |

On `source_excluded` and `independent` queries, `INT8` required **`660×` and `986×` fewer exact FP64 candidates** than `INT4` (`2.13×`–`2.26×` faster p95) and held **`1,000 / 1,000` seed hits** across all three regimes.

## #4 (High) — Genuinely Uncapped Baseline vs `128M / 160M / 192M` (Real Cached `100k` FiQA+TREC-COVID)
3 randomized paired reps × `100` held-out real queries per cell (`300 / 300` exact FP64 winners in every cell).

| Cap | Method | p50 ms | p95 ms | `read_mb` | `VmHWM` | `majflt` | Exact Winners |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| **`128M`** | `direct_fp32_mmap` | `58.64` | `79.98` | `10,052.4 MB` | `141.3 MB` | `1,536.3` | `300 / 300` |
| **`128M`** | `fused_avx2_int4_pread` | `6.89` | `13.84` | `14.4 MB` | **`52.6 MB`** | `0.0` | `300 / 300` |
| **`128M`** | **`fused_avx2_int8_pread`** | **`4.64`** | **`6.75`** | **`3.9 MB`** | `70.8 MB` | **`0.0`** | `300 / 300` |
| **`160M`** | `direct_fp32_mmap` | `29.13` | `52.88` | `1,294.5 MB` | `173.3 MB` | `2,986.7` | `300 / 300` |
| **`160M`** | `fused_avx2_int4_pread` | `7.27` | `16.42` | `14.4 MB` | **`52.6 MB`** | `0.0` | `300 / 300` |
| **`160M`** | **`fused_avx2_int8_pread`** | **`4.74`** | **`10.23`** | **`3.9 MB`** | `70.8 MB` | **`0.0`** | `300 / 300` |
| **`192M`** | `direct_fp32_mmap` | `5.84` | `7.02` | `146.5 MB` | `175.3 MB` | `2.0` | `300 / 300` |
| **`192M`** | `fused_avx2_int4_pread` | `7.57` | `16.19` | `14.4 MB` | **`52.6 MB`** | `0.0` | `300 / 300` |
| **`192M`** | **`fused_avx2_int8_pread`** | **`5.11`** | **`9.43`** | **`3.9 MB`** | `70.8 MB` | **`0.0`** | `300 / 300` |
| **`uncapped`** | `direct_fp32_mmap` | `6.29` | `8.35` | `146.5 MB` | `175.3 MB` | `2.0` | `300 / 300` |
| **`uncapped`** | `fused_avx2_int4_pread` | `7.71` | `22.48` | `14.4 MB` | **`52.6 MB`** | `0.0` | `300 / 300` |
| **`uncapped`** | **`fused_avx2_int8_pread`** | **`5.16`** | **`13.69`** | **`3.9 MB`** | `70.9 MB` | **`0.0`** | `300 / 300` |

## #5 (High) — Fixed `INT8` vs Adaptive Precision
- Uncapped on the real `100,000`-document corpus, **`fused_avx2_int8_pread` (`5.16 ms` p50)** is strictly faster than **`fused_avx2_int4_pread` (`7.71 ms` p50)** by **`2.55 ms/query`**, with **`3.7×` fewer backing reads (`3.9 MB` vs `14.4 MB`)**.
- Therefore, paying `10–100` probe queries (`77–771 ms`) to check whether `INT4` can be used **never pays off** (`adaptive_ever_pays_off = false`) — **fixed AVX2+FMA `INT8` is the dominant default** whenever `37.77 MiB` fits alongside the FP32 backing store.
