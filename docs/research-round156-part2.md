# Research Round 156 (Part 2) — Memory Crossover (`64M → uncapped`), INT4 Tail Reads & Score-Gap Prediction

Addressing review **`10c511e`** High items `#7`–`#9` (parent commit **`21b0430c1e26c743bf4ab4e285a305dd9c41e9ad`**).

## Artifacts & Verification
- **Script:** `research_round156_part2.py` (SHA-256: `643f835f4e80b92558588cbfe78b765d5ed20a933c93e7c40e6fb261df7f7d76`)
- **Results:** `runs_v3/research_round156_part2/results.json` (SHA-256: `cb3b3eb799dd8e968b403ff0ff0e7899b2c339ad2c8ab0c3531d03d8a7888da4`)
- **Manifest check:** `sha256sum -c MANIFEST.sha256` -> `results.json: OK`
- **Overall:** `all_ok: true` — `57.49 s` (`OPENBLAS_NUM_THREADS=2`, Linux `btrfs`, `gcc -O3 -mavx512f -mfma`)

## #7 (High) — Physical Memory Crossover (`64M → uncapped`, `MemorySwapMax=0`, `100` Real Queries)

| `MemoryMax` | `AVX-512 INT8` p50 / p95 / p99 (`HWM`) | `AVX-512 INT4` p50 / p95 / p99 (`HWM`) | `FP32 mmap` p50 / p95 / p99 (`HWM`) |
| --- | ---: | ---: | ---: |
| **`64M`** | **`4.78 / 6.19 / 7.00 ms`** (`71.5 MB`) | `18.37 / 62.86 / 78.33 ms` (`54.6 MB`) | `43.70 / 53.39 / 60.65 ms` (`77.9 MB`) |
| **`80M`** | **`4.38 / 5.59 / 6.25 ms`** (`71.3 MB`) | `15.11 / 52.15 / 71.90 ms` (`54.6 MB`) | `43.80 / 55.00 / 76.98 ms` (`92.6 MB`) |
| **`96M`** | **`4.32 / 5.67 / 7.01 ms`** (`71.6 MB`) | `13.30 / 51.27 / 73.88 ms` (`54.6 MB`) | `43.75 / 49.66 / 50.46 ms` (`109.7 MB`) |
| **`112M`** | **`4.27 / 5.20 / 5.80 ms`** (`71.6 MB`) | `10.23 / 35.83 / 69.97 ms` (`54.6 MB`) | `52.36 / 64.19 / 77.11 ms` (`125.9 MB`) |
| **`128M`** | **`4.27 / 5.01 / 5.26 ms`** (`71.4 MB`) | `8.86 / 39.10 / 74.38 ms` (`54.6 MB`) | `56.78 / 66.64 / 71.16 ms` (`142.1 MB`) |
| **`160M`** | **`4.31 / 5.25 / 5.64 ms`** (`71.2 MB`) | `5.95 / 35.89 / 69.67 ms` (`54.6 MB`) | `30.58 / 38.93 / 49.00 ms` (`173.9 MB`) |
| **`uncapped`** | **`4.26 / 5.34 / 5.84 ms`** (`71.5 MB`) | `5.92 / 38.17 / 69.55 ms` (`54.5 MB`) | `6.72 / 8.08 / 48.18 ms` (`177.0 MB`) |

- All three methods completed cleanly down to **`64M`** (`0` OOMs); **`fused_avx512_int8_pread`** stayed flat at **`4.26–4.78 ms` p50** and **`5.26–7.01 ms` p99** across the **entire 64 MiB to uncapped range** with `0` major faults.

## #8 (High) — INT4 Tail Read-Order Analysis (`200` Real Queries, `200 / 200` Exact Winner Match)
- `unsorted` p99: **`5.01 ms`**
- `page_sorted` p99: **`4.89 ms`** (modest win)
- `coalesced` p99: **`8.08 ms`** (worse on sparse runs due to extra allocation/matrix copy overhead)

## #9 (High) — Predicting Reranking Cost From Initial Seed Score Gap (`400` Real Queries)
- **`k = 1`:** Spearman `rho = -0.609` (strong negative correlation: wider gap → fewer extra candidates).
- **`k = 10`:** Spearman `rho = -0.069`; **`k = 50`:** Spearman `rho = -0.036` (the top-1-to-kth gap loses predictive power at larger `k`; the relevant statistic is the density near rank `k`).
