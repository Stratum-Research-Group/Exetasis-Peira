# Research Round 153 (Part 2) — Matched 1,000-Query Bootstrap CIs, Higham `gamma_d` Bound & Break-Even Economics

Addressing review **`5e3d7bf`** High items `#4`–`#6` (parent commit **`7e4c5facdd0b0770965d635a0ca60d329aa3581c`**). Combined with Round 153 Part 1 (`#1`–`#3`), **all six Round 153 items from review `5e3d7bf` are complete and verified (`all_ok: true`).**

## Artifacts & Verification
- **Script:** `research_round153_part2.py` (SHA-256: `b0877b6f5ec5abf95e67d2d72a587a5cbfaa5c77948f2e0fe6d92f77fc6cb31e`)
- **Results:** `runs_v3/research_round153_part2/results.json` (SHA-256: `66a18271d0fb5ae5e76ca4e7cf622052fc56465330e6b53af91ebf45225de7b9`)
- **Manifest check:** `sha256sum -c MANIFEST.sha256` -> `results.json: OK`
- **Overall:** `all_ok: true` — `93.41 s` (`OPENBLAS_NUM_THREADS=2`, Linux `btrfs`, `gcc -O3 -mavx512f -mfma`)

## #4 (High) — Matched `5 × 1,000` Held-Out Real Query Latency (`uncapped`, Real `100k` FiQA+TREC-COVID)

| Method | p50 ms | p95 ms | p99 ms | `VmHWM` | Exact Top-10 |
| --- | ---: | ---: | ---: | ---: | --- |
| `direct_fp32_mmap` (OpenBLAS) | `6.44` | `7.71` | `8.51` | `178.3 MB` | `5,000 / 5,000` |
| `fused_avx2_int8_pread` | `4.65` | `5.97` | `7.12` | `73.1 MB` | `5,000 / 5,000` |
| **`fused_avx512_int8_pread`** | **`4.24`** | **`5.63`** | **`6.75`** | **`73.1 MB`** | **`5,000 / 5,000`** |

- **Launch-paired bootstrap 95% confidence intervals (2,000 resamples):**
  - `avx512 - avx2` **p50:** `[-0.451 ms, -0.356 ms]` (strictly faster!)
  - `avx512 - avx2` **p95:** `[-0.463 ms, -0.220 ms]` (strictly faster!)
  - `avx512 - fp32` **p50:** `[-2.234 ms, -2.171 ms]` (**`1.52×` faster** genuinely uncapped with **`2.44×` less peak RSS**!)

## #5 (High) — Exact Top-5 (8 Seeds) & Explicit Higham `gamma_d` Rounding Bound
- **`300 / 300`** exact ordered top-5 matches across `source_present`, `source_excluded`, and `independent` queries (with intentional ties on rows `0, 1, 2`) + sparse masks `{0, 1, 3, 5}` (`sparse_ok = true`).
- **Key mathematical finding:** at `d = 384`, Higham's FP32 dot-product rounding bound is `gamma_384 = 2.289e-05` (`mean_fp32_dot_err = 2.289e-05` vs `mean_quant_res = 7.180e-03`), which **exceeds the fixed `1e-5` padding on all `5,000 / 5,000` rows**. Using `quant_res + gamma_d * ||D_hat_i||_2` removes this arbitrary fixed constant cleanly.

## #6 (High) — Break-Even Economics (`ceil(C / s)`)
- On the real `100,000`-doc corpus (Round 151 Part 2 uncapped): `INT8 = 5.162 ms`, `INT4 = 7.708 ms` → `s = -2.545 ms/query` → **`"no_break_even"`**. Switching to `INT4` never pays off; **fixed `AVX-512F INT8` is the strictly dominant baseline**.
