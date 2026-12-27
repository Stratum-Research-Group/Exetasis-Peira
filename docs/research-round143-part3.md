# Research Round 143 (Part 3) — True Per-Process `VmHWM` RSS & `btrfs` I/O Benchmark

Completing Round 143 item `#6` from review **`7692680`** (parent commit **`44a7751132684b69204879767c4c6eb0556e6317`**).

## Artifacts & Verification
- **Script:** `research_round143_part3.py` (SHA-256: `b35bcd271033ee1112459860bfcf66d22470f61c46ceac81fcd6bf5b1994312d`)
- **Results:** `runs_v3/research_round143_part3/results.json` (SHA-256: `b1cfe1bbb0b35daa523dee9b9576a3021237012e32f870afb3a30ba42a8cb52a`)
- **Manifest check:** `sha256sum -c MANIFEST.sha256` -> `results.json: OK`
- **Overall:** `all_ok: true` (script exits non-zero on any failure) — `3.57 s` (`OPENBLAS_NUM_THREADS=2`, Linux `btrfs`, `gcc -O3 -march=native`)

## Method
Two-phase execution eliminates the parent RSS high-water mark inheritance observed in Round 142 Part 3:
1. `--prepare` runs in a separate process that writes `orig.bin`, `q.npy`, `ref.npy`, packed INT4 arrays, and compiled `fused_int4.so`, then exits.
2. A fresh tiny launcher invokes each mode in a brand-new child process and records `/proc/self/status` **`VmHWM`** (true peak physical RSS) and `/proc/self/io` **`read_bytes`**.

## Results Summary (`100,000 × 384`, `25` Held-Out Queries, Real Linux `btrfs`)

| Mode | `fadvise` | True Peak RSS (`VmHWM`) | `read_bytes` MB | `p50` ms | `p95` ms | Agree |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `direct_fp32_mmap` | `NORMAL` | `174.84 MB` | `153.60 MB` | `5.31 ms` | **`5.80 ms`** | `25/25` |
| `direct_fp32_mmap` | `RANDOM` | `174.83 MB` | `153.60 MB` | `5.26 ms` | `6.41 ms` | `25/25` |
| `fused_c_int4_pread` | `NORMAL` | **`57.80 MB`** (`-66.9%`) | `18.41 MB` (`-88.0%`) | `16.37 ms` | `25.16 ms` | `25/25` |
| **`fused_c_int4_pread`** | **`RANDOM`** | **`57.89 MB`** (`-66.9%`) | **`4.10 MB`** (`-97.3%`) | `14.85 ms` | `22.93 ms` | **`25/25`** |

**Conclusion:** Under cold `btrfs` backing reads with `POSIX_FADV_RANDOM`, `fused_c_int4_pread` uses **`3.02×` less true physical RSS** (`57.89 MB` vs `174.84 MB` including Python/NumPy runtime overhead) and **`37.5×` less backing I/O** (`4.10 MB` vs `153.60 MB`) while maintaining **`25/25` exact FP64 winners**.
