# Research Round 150 (Part 5) — Full 100,000 Real-Document, 1,000 Held-Out Query Cgroup v2 Benchmark

Closes review **`57a4077`** High item **`#6`** (parent commit **`9b17ded9ec1e2d1ea0fe6625489fcb85633c25e1`**).

## Artifacts & Verification
- **Script:** `research_round150_part5.py` (SHA-256: `ecfe5c59ff06306ebccac7476a6a3d81c970c3cf3424249071f056f1992af0de`)
- **Results:** `runs_v3/research_round150_part5/results.json` (SHA-256: `772ca39f91c85d36ba7181d5fb9861defc81f8e21cfc4b68871fd2544866aea0`)
- **Manifest check:** `sha256sum -c MANIFEST.sha256` -> `results.json: OK`
- **Overall:** `all_ok: true` — `315.01 s` (`OPENBLAS_NUM_THREADS=2`, Linux `btrfs`, `gcc -O3 -mavx2 -mfma`, CUDA `all-MiniLM-L6-v2` offline encode `158.33 s`)

## Real Corpus & Storage Accounting
- **Documents (`100,000` distinct real):** all `57,638` BEIR **FiQA** documents + first `42,362` distinct BEIR **TREC-COVID** documents (`d = 384`, unit-normalized FP32).
- **Queries (`1,000` strictly held-out real, zero overlap with `train`):** all `648` FiQA `test` + first `352` FiQA `dev` queries with ground-truth qrels.
- **Storage & packing:**
  - `fp32_backing_bytes`: `153,600,000 B` (`146.48 MiB`)
  - `int4_packed_total_bytes`: `20,400,000 B` (`19.45 MiB`, pack `0.558 s`)
  - `int8_packed_total_bytes`: `39,600,000 B` (`37.77 MiB`, pack `0.322 s`)

## Cgroup v2 `btrfs` Results (`MemorySwapMax=0`, 2 Randomized Paired Reps)
Cold pass: `50` queries after `POSIX_FADV_DONTNEED`. Warm pass: all `1,000` held-out queries for packed kernels (`100` for `direct_fp32_mmap` so thrashing caps complete cleanly).

| Cap | Method | Cold p50 / p95 | Warm p50 / p95 | Warm `read_mb` | `VmHWM` | Warm `majflt` | Mean Cands | Exact Top-10 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **`128M`** | `direct_fp32_mmap` | `63.21 / 75.33 ms` | `58.70 / 70.00 ms` | `11,979.2 MB` | `142.3 MB` | `967.0` | `100,000.0` | `200 / 200` |
| **`128M`** | `fused_avx2_int4_pread` | `12.22 / 68.93 ms` | `12.84 / 70.42 ms` | `313.0 MB` | **`64.0 MB`** | `0.0` | `305.5` | **`2,000 / 2,000`** |
| **`128M`** | **`fused_avx2_int8_pread`** | **`4.94 / 6.41 ms`** | **`4.40 / 5.70 ms`** | **`51.6 MB`** | `82.3 MB` | **`0.0`** | **`12.2`** | **`2,000 / 2,000`** |
| **`160M`** | `direct_fp32_mmap` | `47.26 / 67.68 ms` | `51.49 / 65.01 ms` | `5,182.6 MB` | `174.4 MB` | `3,353.5` | `100,000.0` | `200 / 200` |
| **`160M`** | `fused_avx2_int4_pread` | `12.13 / 58.12 ms` | `5.41 / 8.73 ms` | `40.7 MB` | **`64.2 MB`** | `0.0` | `305.5` | **`2,000 / 2,000`** |
| **`160M`** | **`fused_avx2_int8_pread`** | **`4.71 / 5.63 ms`** | **`4.33 / 5.47 ms`** | `54.5 MB` | `82.2 MB` | **`0.0`** | **`12.2`** | **`2,000 / 2,000`** |
| **`192M`** | `direct_fp32_mmap` | `6.86 / 7.69 ms` | `6.37 / 7.31 ms` | `0.0 MB` | `188.1 MB` | `0.0` | `100,000.0` | `200 / 200` |
| **`192M`** | `fused_avx2_int4_pread` | `11.06 / 57.48 ms` | `5.37 / 8.19 ms` | `30.1 MB` | **`64.3 MB`** | `0.0` | `305.5` | **`2,000 / 2,000`** |
| **`192M`** | **`fused_avx2_int8_pread`** | **`4.79 / 5.69 ms`** | **`4.45 / 5.99 ms`** | `54.5 MB` | `82.1 MB` | **`0.0`** | **`12.2`** | **`2,000 / 2,000`** |

## Relevance (Full 1,000 Held-Out Queries, Identical Across Certified Methods)
- **Packed `INT4` & `INT8` (all 1,000 held-out queries):** `Recall@10 = 0.4521`, `nDCG@10 = 0.3777`, `MRR@10 = 0.4537` (`2,000 / 2,000` exact ordered top-10 agreement with full FP64 oracle across every cap!).
- **Note on `direct_fp32_mmap` relevance row:** evaluated on the first `100` queries (`n_q = 100`), so its subset `nDCG@10 = 0.4279` reflects that smaller 100-query slice rather than a ranking difference (`200 / 200` exact top-10 match with the same FP64 oracle).

## Key Takeaways
- **`fused_avx2_int8_pread` wins every single cap on both cold AND warm latency**, with **zero major page faults** and **`2,000 / 2,000` exact top-10 agreement** at every cap:
  - At **`128M`**: **`13.35×` faster warm p50 / `12.28×` faster warm p95** (`4.40 / 5.70 ms` vs `58.70 / 70.00 ms`), **`232×` fewer warm backing reads** (`51.6 MB` vs `11,979.2 MB`).
  - At **`192M`** (above the `146.48 MiB` FP32 backing file): **`1.43×` faster warm p50** (`4.45 ms` vs `6.37 ms`) and **`1.43×` faster cold p50** (`4.79 ms` vs `6.86 ms`), with **`2.29×` smaller peak RSS** (`82.1 MB` vs `188.1 MB`).
- On real documents, `INT8` averaged only **`12.2`** exact FP64 candidates (`10` seeds + `2.2` extra) vs **`305.5`** for `INT4` (**`25.1×` fewer candidates**).
