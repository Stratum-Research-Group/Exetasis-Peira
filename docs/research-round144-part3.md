# Research Round 144 (Part 3) — Equal Enforced Physical Memory (`MemoryMax=96M`, `MemorySwapMax=0`)

Completing Round 144 item `#6` from review **`912515a`** (parent commit **`1feec1df7766d9570688e2700df2576df2c6c975`**).

## Artifacts & Verification
- **Script:** `research_round144_part3.py` (SHA-256: `7af4d25466f7a028f0998b6fb6562e00cbfb65bca502924d60a44b86b5a00360`)
- **Results:** `runs_v3/research_round144_part3/results.json` (SHA-256: `efd3d6662617d1906eeeff3019c44ffb62aa2a5ce2fa5d47436f6be7e1a9db20`)
- **Manifest check:** `sha256sum -c MANIFEST.sha256` -> `results.json: OK`
- **Overall:** `all_ok: true` (script exits non-zero on any failure) — `3.28 s` (`OPENBLAS_NUM_THREADS=2`, Linux `btrfs`, `systemd-run --user --scope -p MemoryMax=96M -p MemorySwapMax=0`, `gcc -O3 -march=native`)

## Results Summary (`100,000 × 384`, `153.60 MB` Corpus, `10` Held-Out Queries, `96M` Hard RAM Cap, `0` Swap)

| Mode | `fadvise` | True Peak RSS (`VmHWM`) | `read_bytes` MB | `p50` ms | `p95` ms | Agree |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `direct_fp32_mmap` | `NORMAL` | `108.18 MB` | `1,546.65 MB` | `48.13 ms` | `55.49 ms` | `10/10` |
| `direct_fp32_mmap` | `RANDOM` | `106.81 MB` | `1,570.71 MB` | `53.85 ms` | `85.90 ms` | `10/10` |
| `fused_c_int4_pread` | `NORMAL` | **`57.71 MB`** | `2.11 MB` | `16.08 ms` | `27.08 ms` | `10/10` |
| **`fused_c_int4_pread`** | **`RANDOM`** | **`57.74 MB`** | **`1.64 MB`** | **`16.68 ms`** | **`25.91 ms`** | **`10/10`** |

## Key Finding
Under an identical kernel-enforced **`96 MB` physical RAM ceiling with zero swap**, `direct_fp32_mmap` (`153.60 MB`) cannot stay resident and re-reads **`1,546.65–1,570.71 MB`** from `btrfs` across just `10` queries. `fused_c_int4_pread` fits comfortably inside `96 MB` (`57.74 MB` `VmHWM`), achieving:
- **`3.31×` lower `p95` latency** than `direct_fp32_mmap RANDOM` (`25.91 ms` vs `85.90 ms`) and **`2.14×` lower** than `direct_fp32_mmap NORMAL` (`55.49 ms`)
- **`958×` less physical backing I/O** (`1.64 MB` vs `1,570.71 MB`, **`-99.90%`**)
- **`1.85×` lower peak RSS** (`57.74 MB` vs `106.81 MB`)
- **`10 / 10` exact FP64 winners**
