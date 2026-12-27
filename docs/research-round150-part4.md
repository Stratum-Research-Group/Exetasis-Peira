# Research Round 150 (Part 4) — AVX2+FMA Packed `INT8` & `INT4` Beat `FP32` OpenBLAS Across Every Cgroup Cap

Follow-up optimization to Round 150 Part 3 (parent commit **`8b19794898de7606768ab7dd5bde84b8ac49e1e7`**), addressing review **`57a4077`**'s call for genuine packed-kernel performance validation.

> **Scope note:** Runs on the same synthetic `100,000 × 384` mixed clustered corpus (`146.48 MiB` FP32 backing) on real Linux **`btrfs`**. Review `57a4077` `#6`'s requirement for `>= 100,000` distinct **real** documents remains explicitly open until an external `100k+` retrieval corpus is staged locally.

## Artifacts & Verification
- **Script:** `research_round150_part4.py` (SHA-256: `d76d97d7db5e67cdd357bf674a4da78bb50048b0d2a9ba0fd560ef3ddc42096e`)
- **Results:** `runs_v3/research_round150_part4/results.json` (SHA-256: `c100e24c30982d9d076db7500e722a05552e663b712b282525e78958c073ddf1`)
- **Manifest check:** `sha256sum -c MANIFEST.sha256` -> `results.json: OK`
- **Compiler:** `gcc -O3 -mavx2 -mfma -shared -fPIC`
- **Overall:** `all_ok: true` — `17.65 s` (`OPENBLAS_NUM_THREADS=2`, Linux `btrfs`)

## Cgroup v2 `btrfs` Results (`100,000 × 384`, `MemorySwapMax=0`, 3 Randomized Paired Reps × 20 Queries)

| `MemoryMax` | Method | p50 ms | p95 ms | `read_mb` | `VmHWM` | `majflt` | Exact FP64 Winners |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| **`128M`** | `direct_fp32_mmap` (OpenBLAS) | `66.14` | `87.19` | `2,093.6 MB` | `141.1 MB` | `262.3` | `60 / 60` |
| **`128M`** | **`fused_avx2_int4_pread`** | **`5.17`** | **`10.20`** | **`0.5 MB`** | **`52.4 MB`** | **`0.0`** | `60 / 60` |
| **`128M`** | **`fused_avx2_int8_pread`** | **`4.85`** | **`9.98`** | **`0.5 MB`** | **`70.7 MB`** | **`0.0`** | `60 / 60` |
| **`160M`** | `direct_fp32_mmap` (OpenBLAS) | `25.91` | `59.07` | `413.7 MB` | `173.4 MB` | `410.0` | `60 / 60` |
| **`160M`** | **`fused_avx2_int4_pread`** | **`5.46`** | **`10.70`** | **`0.5 MB`** | **`52.4 MB`** | **`0.0`** | `60 / 60` |
| **`160M`** | **`fused_avx2_int8_pread`** | **`6.79`** | **`12.29`** | **`0.5 MB`** | **`70.7 MB`** | **`0.0`** | `60 / 60` |
| **`192M`** | `direct_fp32_mmap` (OpenBLAS) | `6.22` | `11.07` | `146.5 MB` | `175.2 MB` | `2.0` | `60 / 60` |
| **`192M`** | **`fused_avx2_int4_pread`** | **`5.13`** | **`9.64`** | **`0.5 MB`** | **`52.4 MB`** | **`0.0`** | `60 / 60` |
| **`192M`** | **`fused_avx2_int8_pread`** | **`4.59`** | **`8.38`** | **`0.5 MB`** | **`70.7 MB`** | **`0.0`** | `60 / 60` |

## Key Breakthrough
- **Unconstrained (`192M`):** Both AVX2+FMA packed kernels **beat `direct_fp32_mmap` OpenBLAS** (`4.59 ms` p50 / `8.38 ms` p95 for `INT8` = **`1.36×` faster**; `5.13 ms` / `9.64 ms` for `INT4` = **`1.21×` faster**), while using `2.48×`–`3.34×` less peak RSS (`70.7` / `52.4 MB` vs `175.2 MB`).
- **Constrained (`128M`):** **`fused_avx2_int8_pread`** is **`13.64×` faster p50 / `8.74×` faster p95** (`4.85 ms` vs `66.14 ms`) and **`fused_avx2_int4_pread`** is **`12.79×` faster p50 / `8.55×` faster p95**, cutting backing reads from **`2,093.6 MB` to `0.5 MB`** (`0.0` major faults).
- **Speedup vs scalar C (Part 3, `128M`):** `INT4` improved `2.76×` (`14.28 → 5.17 ms`), and **`INT8` improved `5.21×` (`25.25 → 4.85 ms`)** — making `INT8` faster than `INT4` at `128M` and `192M` because it avoids nibble unpacking/interleaving.
