# Research Round 152 — AVX-512F vs AVX2+FMA Packed `INT8` vs `FP32` OpenBLAS on Real 100k FiQA+TREC-COVID

Proactive follow-up to Round 151 (parent commit **`2491308bfe86f788f7ab08571c93f4c678e8e036`**), evaluating a 16-wide **AVX-512F** `fused_int8_dot_f64_masked_avx512` kernel against **AVX2+FMA** `INT8` and `direct_fp32_mmap` OpenBLAS on the cached real `100,000 × 384` FiQA+TREC-COVID embeddings (`3` randomized paired reps × `200` held-out real queries per cell, real Linux **`btrfs`**).

## Artifacts & Verification
- **Script:** `research_round152.py` (SHA-256: `e51d6b92635d8742002206ccf32818dc37874518db2e826b5539b58d554b58f6`)
- **Results:** `runs_v3/research_round152/results.json` (SHA-256: `ad949055f7df0a4af37f35c448b23241f5c15fc14a4997980fa064697f30de79`)
- **Manifest check:** `sha256sum -c MANIFEST.sha256` -> `results.json: OK`
- **Compiler:** `gcc -O3 -mavx512f -mfma -shared -fPIC`
- **AVX2 vs AVX-512F max abs diff:** `8.941e-08`
- **Overall:** `all_ok: true` — `58.02 s` (`OPENBLAS_NUM_THREADS=2`, Linux `btrfs`)

## Results (`100,000 × 384` Real Embeddings, `3 × 200` Held-Out Real Queries)

| Cap | Method | p50 ms | p95 ms | `read_mb` | `VmHWM` | `majflt` | Exact Top-10 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| **`128M`** | `direct_fp32_mmap` | `60.09` | `73.22` | `20,346.0 MB` | `142.0 MB` | `2,929.0` | `600 / 600` |
| **`128M`** | `fused_avx2_int8_pread` | `5.03` | **`6.48`** | `10.8 MB` | `71.7 MB` | `0.0` | `600 / 600` |
| **`128M`** | **`fused_avx512_int8_pread`** | **`4.64`** | `7.34` | **`10.8 MB`** | **`71.6 MB`** | **`0.0`** | `600 / 600` |
| **`uncapped`** | `direct_fp32_mmap` | `6.36` | `7.31` | `146.5 MB` | `177.1 MB` | `2.0` | `600 / 600` |
| **`uncapped`** | `fused_avx2_int8_pread` | `4.95` | `6.42` | `10.8 MB` | **`71.7 MB`** | `0.0` | `600 / 600` |
| **`uncapped`** | **`fused_avx512_int8_pread`** | **`4.67`** | **`5.88`** | **`10.8 MB`** | `71.9 MB` | **`0.0`** | `600 / 600` |

## Key Findings
- **`fused_avx512_int8_pread`** is **`12.95×` faster p50** at `128M` (`4.64 ms` vs `60.09 ms`, **`1,884×` fewer backing reads**, `0.0` major faults) and **`1.36×` faster p50 / `1.24×` faster p95** genuinely uncapped (`4.67 / 5.88 ms` vs `6.36 / 7.31 ms`), with **`2.46×` smaller peak RSS** (`71.9 MB` vs `177.1 MB`).
- **AVX-512F vs AVX2+FMA:** `1.06×–1.08×` faster p50 (`4.64–4.67 ms` vs `4.95–5.03 ms`) and `1.09×` faster uncapped p95 (`5.88 ms` vs `6.42 ms`), confirming the kernel is now largely memory-bandwidth bound at **`37.77 MiB`** packed scan payload (`~8.5 GB/s` single-core streaming throughput).
