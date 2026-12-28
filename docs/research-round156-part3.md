# Research Round 156 (Part 3) — Kernel-Specific Error Bounds, Batching Crossover & Live Packed Updates

Addressing review **`10c511e`** High items `#10`–`#11` and Advanced item `#13` (parent commit **`6f5e77feba4ea5c2d5890d538790ebf257d3ed30`**).

## Artifacts & Verification
- **Script:** `research_round156_part3.py` (SHA-256: `5144ef7f38cf6ec9a99445adb61aef3186036c0ce3b3a3f81e3289e6b95c9bb2`)
- **Results:** `runs_v3/research_round156_part3/results.json` (SHA-256: `817a091fb2e6b9c265069b4b80c2532931e61df149ebe8a83c993ca1517ac220`)
- **Manifest check:** `sha256sum -c MANIFEST.sha256` -> `results.json: OK`
- **Overall:** `all_ok: true` — `3.59 s` (`OPENBLAS_NUM_THREADS=2`, Linux, `gcc -O3 -mavx512f -mfma`)

## #10 (High) — Kernel-Specific `(1 + gamma_m)(1 + u) - 1` Error Bound (`m = d + 16`)
- Tested across exact vector-boundary dimensions **`{15, 16, 31, 32, 33, 383, 384, 385}`** and extreme finite query scales **`{1e-3, 1.0, 1e3}`** for `AVX2 INT8`, `AVX-512 INT8`, and `AVX-512 INT4`.
- **`6,528 / 6,528` checks passed:** **`violations = 0`**, **`max_err_to_bound = 0.0427`** (>23× safety margin).

## #11 (High) — Batching vs Interactive Latency Crossover (`100,000 × 384` Real Embeddings)

| Batch Size `B` | `FP32` GEMM p50 (`q/s`) | `AVX-512 INT8` Scan p50 (`q/s`) | Winner |
| ---: | ---: | ---: | --- |
| **`1`** | `5.69 ms` (`176 q/s`) | **`1.98 ms` (`506 q/s`)** | **`avx512_int8` (`2.87×`)** |
| **`4`** | `14.06 ms` (`285 q/s`) | **`8.41 ms` (`476 q/s`)** | **`avx512_int8` (`1.67×`)** |
| **`16`** | **`16.13 ms` (`992 q/s`)** | `33.62 ms` (`476 q/s`) | **`fp32_gemm` (`2.08×`)** |
| **`64`** | **`29.20 ms` (`2,192 q/s`)** | `130.49 ms` (`490 q/s`) | **`fp32_gemm` (`4.47×`)** |

**Rule:** `AVX-512 INT8` wins interactive/small-batch (`B ≤ 8`); `FP32` GEMM takes over for large-batch offline throughput (`B ≥ 16`).

## #13 (Advanced) — Live Packed `INT8` Index Updates (`bit_exact_parity = true`)

| Update Fraction | Rows | Full Rebuild | Delta Overlay | Speedup | Extra Bytes |
| ---: | ---: | ---: | ---: | ---: | ---: |
| **`1%`** | `1,000` | `131.21 ms` | **`0.56 ms`** | **`235.7×`** | **`0.38 MB`** |
| **`5%`** | `5,000` | `125.41 ms` | **`2.87 ms`** | **`43.7×`** | **`1.89 MB`** |
| **`20%`** | `20,000` | `127.91 ms` | **`19.54 ms`** | **`6.5×`** | **`7.55 MB`** |
