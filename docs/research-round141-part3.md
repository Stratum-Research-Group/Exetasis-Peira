# Research Round 141 (Part 3) — Fused C INT4 Unpack-and-Dot Kernel (`4.14×` Faster, `0 MB` Scratch)

Completing Round 141 item `#6` from review **`72eda55`** (parent commit **`549abb3155a5f8580fa32878809fccd55c674305`**).

## Artifacts & Verification
- **Script:** `research_round141_part3.py` (SHA-256: `550a9a644d09a91bf521529b2059587f1f111bf22530e8c826d92addcbc9bbef`)
- **Results:** `runs_v3/research_round141_part3/results.json` (SHA-256: `ac7af4768877d1f46a39e96a1190cf66b6cfb53d22a50a7cdba0c5ed20fc33bc`)
- **Manifest check:** `sha256sum -c MANIFEST.sha256` -> `results.json: OK`
- **Overall:** `all_ok: true` (script exits non-zero on any failure) — `9.74 s` (`OPENBLAS_NUM_THREADS=2`, Linux, `gcc -O3 -march=native`)

## Results Summary (`100,000 × 384`, `50` Held-Out Queries)
Single-threaded fused C kernel (`fused_int4_dot_norm_f64`) decodes both 4-bit nibbles with the exact reference offset (`7.0`) and accumulates the dot product directly in registers with zero unpacked float tile allocation (`max_score_diff_c_vs_ref = 2.086e-07`).

| Method | Resident Array Bytes | Scratch Bytes | `p50` ms | `p95` ms | vs `ref_unpack` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `direct_fp32` (2-thread OpenBLAS) | `153.60 MB` | `0 B` | `6.19 ms` | `6.98 ms` | `8.10×` |
| **`fused_c_int4` (1-thread scalar C)** | **`20.00 MB`** | **`0 B`** | **`12.16 ms`** | **`13.66 ms`** | **`4.14×`** |
| `ref_unpack_int4` (`tile=4,096`) | `20.00 MB` | `6.29 MB` | `48.19 ms` | `56.49 ms` | `1.00×` |
| `lut_unpack_int4` (`tile=4,096`, fixed `-7.0`) | `20.00 MB` | `6.29 MB` | `90.60 ms` | `120.25 ms` | `0.47×` |

**Takeaway:** Fusing INT4 unpack and dot product in compiled C eliminates the `6.29 MB` unpack scratch buffer and cuts scan+score `p95` latency by **`4.14×`** vs `ref_unpack_int4` (`8.80×` vs `lut_unpack_int4`), landing within **`1.96×`** of 2-thread OpenBLAS FP32 (`13.66 ms` vs `6.98 ms`) while holding **`7.68×` less resident vector memory** (`20.00 MB` vs `153.60 MB`).
