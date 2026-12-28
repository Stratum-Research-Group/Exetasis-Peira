# Research Round 155 (Part 2) — Matched `10 × 1,000`-Query `128M` Cgroup Benchmark & Native Arithmetic Bound

Addressing review **`cdfe3b2`** High items `#4`–`#5` (parent commit **`963841cf049a59b4b208ab028b67be9acb172b0f`**).

## Artifacts & Verification
- **Script:** `research_round155_part2.py` (SHA-256: `662bb98d28ebe446634a8f88df6b2e8e6848491b5c0f2ef705b29a7b3a4beae0`)
- **Results:** `runs_v3/research_round155_part2/results.json` (SHA-256: `3d59e93f417665956b9390372b131a1f2c19dff64810469077f9e5b8a856a775`)
- **Manifest check:** `sha256sum -c MANIFEST.sha256` -> `results.json: OK`
- **Overall:** `all_ok: true` — `185.44 s` (`OPENBLAS_NUM_THREADS=2`, Linux `btrfs`, `gcc -O3 -mavx512f -mfma`)

## #4 (High) — Matched `10 × 1,000`-Query `128M` Cgroup v2 `btrfs` Benchmark (`MemorySwapMax=0`)
All three native packed kernels ran on the exact same `100,000 × 384` real FiQA+TREC-COVID embeddings and all `1,000` held-out real queries across `10` randomized paired launches (`10,000 / 10,000` exact top-10, `0.0` major faults).

| Method (`128M`) | p50 ms | p95 ms | p99 ms | `read_mb` | `VmHWM` | Mean Cands | Exact Top-10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `fused_avx512_int4_pread` | `6.27` | `14.87` | `35.03` | `351.9 MB` | **`56.2 MB`** | `305.6` | `10,000 / 10,000` |
| `fused_avx2_int8_pread` | `4.72` | `6.34` | `7.59` | `57.4 MB` | `73.3 MB` | `12.2` | `10,000 / 10,000` |
| **`fused_avx512_int8_pread`** | **`4.27`** | **`5.67`** | **`6.75`** | **`57.3 MB`** | `73.3 MB` | **`12.2`** | **`10,000 / 10,000`** |

### 50,000-Resample Paired Bootstrap 95% CIs (`128M`)
- `avx512_int8 - avx2_int8` **p99:** **`[-1.714 ms, -0.161 ms]`** (strictly faster!)
- `avx512_int8 - avx512_int4` **p50:** **`[-2.133 ms, -1.885 ms]`** (strictly faster!)
- `avx512_int8 - avx512_int4` **p99:** **`[-29.204 ms, -27.366 ms]`** (**`5.19×` faster p99**, **`6.14×` fewer backing reads**, trading `+17.1 MB` RSS over `INT4`!)

## #5 (High) — Native Arithmetic Rounding Bound Validation
- Tested implemented `fused_int8_dot_f64_masked_avx2`, `fused_int8_dot_f64_masked_avx512`, and `fused_int4_dot_f64_masked_avx512` across tail dimensions **`{30, 384, 386}`** and non-unit query scales **`{0.1, 1.0, 3.7, 100.0}`** against exact FP64 scaled integer dot products.
- **`9,216 / 9,216` checks passed:** **`violations = 0`**, **`max_err_to_bound = 0.0793`** (more than `12×` safety margin below `(gamma_d + u32) * ||D_hat_i||_2 * ||q||_2`).
