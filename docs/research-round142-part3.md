# Research Round 142 (Part 3) — Isolated-Process Linux `btrfs` Benchmark (`-97.3%` Backing I/O)

Completing Round 142 item `#6` from review **`230d49c`** (parent commit **`198aa8ff11b9fb2469ce44e33f6a3c5286f06334`**).

## Artifacts & Verification
- **Script:** `research_round142_part3.py` (SHA-256: `c3a4aafb80e773c5249a2fff35666d8235698cde899f98bf9a43b84abf991b6c`)
- **Results:** `runs_v3/research_round142_part3/results.json` (SHA-256: `a88c774bdaf5057f406b567d2c2a66cedb624ea99755be254e9057008cc4adf4`)
- **Manifest check:** `sha256sum -c MANIFEST.sha256` -> `results.json: OK`
- **Overall:** `all_ok: true` (script exits non-zero on any failure) — `3.13 s` (`OPENBLAS_NUM_THREADS=2`, Linux `btrfs`, `gcc -O3 -march=native`)

## Results Summary (`100,000 × 384`, `25` Held-Out Queries, Separate Child Processes)
Each method ran in its own child process against the same `153.60 MB` `orig.bin` file on Linux `btrfs`, evicted with `POSIX_FADV_DONTNEED` prior to timing, with `posix_fadvise` applied directly to the mapped/read file descriptor.

| Mode | `fadvise` | `read_bytes` MB | `p50` ms | `p95` ms | Agree |
| --- | --- | ---: | ---: | ---: | --- |
| `direct_fp32_mmap` | `NORMAL` | `153.60 MB` | `5.51 ms` | `9.54 ms` | `25/25` |
| `direct_fp32_mmap` | `RANDOM` | `153.60 MB` | `6.13 ms` | **`6.98 ms`** | `25/25` |
| `fused_c_int4_pread` | `NORMAL` | `19.18 MB` (`-87.5%`) | `15.01 ms` | `24.23 ms` | `25/25` |
| **`fused_c_int4_pread`** | **`RANDOM`** | **`4.10 MB` (`-97.3%`)** | `15.89 ms` | `25.38 ms` | **`25/25`** |

**Measurement note:** On this Linux kernel, `resource.getrusage(RUSAGE_SELF).ru_maxrss` reported `1397.84 MB` uniformly across all four child processes because `fork()` inherits the parent process's RSS high-water mark before `execve()` (reflecting the parent's `100k × 384` data generation buffers). Measuring true per-process physical RSS under an enforced cap requires a standalone launcher or cgroup `memory.peak`. The `/proc/self/io` `read_bytes` counters are per-process and unaffected: `fused_c_int4_pread` under `POSIX_FADV_RANDOM` cut backing reads from **`153.60 MB` to `4.10 MB` (`-97.3%`)** with `25/25` exact FP64 winners.
