# Research Round 157 (Part 2) — Executed Selector, Exact `B=8` Crossover, `ρ=0.985` Local Density Predictor & Paraphrased Recall

Addressing review **`1324d5b`** High items `#5`–`#8` (parent commit **`407d92671288426ce8bd36e2dcc6b7e4949bcd28`**).

## Artifacts & Verification
- **Script:** `research_round157_part2.py` (SHA-256: `35be2332808d73d0d998f068554649957140c201298fa574582f007a236e5b9f`)
- **Results:** `runs_v3/research_round157_part2/results.json` (SHA-256: `b398c8dbe4cd67a6ef4d2aaf1778a7977bc525318fb0ab6f958b4188878a8ae6`)
- **Manifest check:** `sha256sum -c MANIFEST.sha256` -> `results.json: OK`
- **Overall:** `all_ok: true` — `14.68 s` (`OPENBLAS_NUM_THREADS=2`, Linux, `gcc -O3 -mavx512f -mfma`)

## Results Summary

### #5 (High) — Executed Adaptive Selector (`50` Real Probes → `950` Disjoint FiQA Queries)
- Selector chose **`int8`** (`probe_total_ms = 344.6 ms`).
- Total cumulative wall time: **`fixed_int8 = 2,870.3 ms`** · `adaptive = 3,064.2 ms` · `fixed_int4 = 3,606.9 ms` → **`no_break_even_int8_faster`**.

### #6 (High) — Fine End-to-End Batch Crossover (`100,000 × 384` Real Embeddings)
- **`B = 4`:** `AVX-512 INT8` `7.43 ms` vs `FP32` `13.18 ms` → **`avx512_int8`**
- **`B = 6`:** `AVX-512 INT8` `10.78 ms` vs `FP32` `14.46 ms` → **`avx512_int8`**
- **`B = 8`:** `FP32` `14.30 ms` vs `AVX-512 INT8` `14.38 ms` → **`fp32_gemm`** (exact crossover!)
- **`B = 10 / 12 / 14 / 16`:** `FP32` `15.68 / 15.74 / 17.25 / 15.40 ms` vs `INT8` `18.04 / 21.33 / 25.42 / 29.44 ms` → **`fp32_gemm`**

### #7 (High) — Local Density Predictor Near Rank `k` (`300` Real Queries)
Using `#{i : approx_i + q_norm * rad_i >= B_approx}` dramatically outperforms the naive top-1 gap:

| `k` | Spearman `rho` | Slowest-Decile FNR |
| ---: | ---: | ---: |
| **`1`** | **`0.9897`** | **`0.100`** |
| **`5`** | **`0.9827`** | **`0.100`** |
| **`10`** | **`0.9847`** | **`0.200`** |
| **`50`** | **`0.9889`** | **`0.133`** |

### #8 (High) — Selective Recall Under Distinct Paraphrased Queries (`σ = 0.18`)
- **`unauthorized_pre_auth = 0`**, optimal reactivation shifted from self-query `λ = 0.5` to **`λ = 0.9`**, achieving **`retain_recall = 0.99`**, **`restore_recall = 0.95`**.

## Remaining Open Item from Review `1324d5b`
- `#4` (Critical): Persistent on-disk replay of `1,000 → 10,000 → 100,000` actual worker operations across real process restarts with injected harmful-update and dropped-publication positive controls.
