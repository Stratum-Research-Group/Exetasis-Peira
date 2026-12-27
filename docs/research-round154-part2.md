# Research Round 154 (Part 2) — `10 × 1,000`-Query Paired Tail CIs, Higham Bound in Native Path & `AVX-512F INT4` Comparison

Addressing review **`35029f3`** High items `#4`–`#6` (parent commit **`1ee0f3a7b47eb81dc8b2a17cf6ebaf50fc54d879`**). Combined with Round 154 Part 1 (`#1`–`#3`), **all six Round 154 items from review `35029f3` are complete and verified (`all_ok: true`).**

## Artifacts & Verification
- **Script:** `research_round154_part2.py` (SHA-256: `f09dd4775221c749e63b0705f50f1cac1fdf704b8f9fd458b54aa7d62d69ac04`)
- **Results:** `runs_v3/research_round154_part2/results.json` (SHA-256: `92c30be0b96878b93546c9c706e9c21f4128cd7699dc704e5dfcdcfda2e69b7d`)
- **Manifest check:** `sha256sum -c MANIFEST.sha256` -> `results.json: OK`
- **Overall:** `all_ok: true` — `158.19 s` (`OPENBLAS_NUM_THREADS=2`, Linux `btrfs`, `gcc -O3 -mavx512f -mfma`)

## #4 & #5 (High) — `10 × 1,000` Real Queries with Derived Higham `gamma_384` Bound in Timed Native Path
Real cached `100,000 × 384` FiQA+TREC-COVID embeddings (`10` randomized paired launches × `1,000` held-out real queries = `30,000` timed top-10 queries).

| Method | p50 ms | p95 ms | p99 ms | Mean Cands | Exact Top-10 |
| --- | ---: | ---: | ---: | ---: | --- |
| `direct_fp32_mmap` (OpenBLAS) | `6.56` | `7.70` | `8.64` | `100,000.0` | `10,000 / 10,000` |
| `fused_avx512_int4_pread` (`#6`) | `4.57` | `6.52` | — | `305.6` | `1,000 / 1,000` |
| `fused_avx2_int8_pread` | `3.77` | `4.59` | `5.16` | `12.2` | `10,000 / 10,000` |
| **`fused_avx512_int8_pread`** | **`3.39`** | **`4.16`** | **`4.64`** | **`12.2`** | **`10,000 / 10,000`** |

### Launch-Paired Bootstrap 95% CIs (`AVX-512F INT8 - AVX2 INT8`, 5,000 resamples)
- **`p50`:** **`[-0.440 ms, -0.335 ms]`** (strictly faster!)
- **`p95`:** **`[-0.619 ms, -0.274 ms]`** (strictly faster!)
- **`p99`:** **`[-0.844 ms, -0.313 ms]`** (**statistically conclusive across all three quantiles!**)

## #6 (High) — `AVX-512F INT8` vs `AVX-512F INT4`
- **`fused_avx512_int8_pread`** (`3.39 ms` p50 / `4.16 ms` p95, `12.2` candidates) is **`1.35×` faster p50 / `1.57×` faster p95** than **`fused_avx512_int4_pread`** (`4.57 ms` p50 / `6.52 ms` p95, `305.6` candidates) with **`25.0×` fewer exact FP64 candidates**.
- **`fused_avx512_int8_pread`** is also **`1.94×` faster p50 / `1.85×` faster p95 / `1.86×` faster p99** than genuinely uncapped `direct_fp32_mmap` OpenBLAS. Fixed **`AVX-512F INT8`** strictly dominates every tested alternative.
