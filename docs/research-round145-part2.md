# Research Round 145 (Part 2) — Packed Top-k Edge Cases & `MemoryMax` Crossover Curve

Completing Round 145 items `#4` and `#5` from review **`8cd126e`** (parent commit **`29ff1565bbb7c5f0f1fda071a3727aa3cb7173e7`**).

## Artifacts & Verification
- **Script:** `research_round145_part2.py` (SHA-256: `9971043f2509bd2a9aeeaf252f1d726ac50b22c061ee2b58e26b0daa62e3b5cc`)
- **Results:** `runs_v3/research_round145_part2/results.json` (SHA-256: `72f37726dab96262dda0327b5af53a09a10eb788abd0d7f17b043b653d08c973`)
- **Manifest check:** `sha256sum -c MANIFEST.sha256` -> `results.json: OK`
- **Overall:** `all_ok: true` (script exits non-zero on any failure) — `6.91 s` (`OPENBLAS_NUM_THREADS=2`, Linux `btrfs`, `systemd-run --user --scope -p MemorySwapMax=0`, `gcc -O3 -march=native`)

## Results Summary

### #4 (High) — Packed Top-k Edge Cases (`ok: true`)
| Edge Case | Returned IDs |
| --- | --- |
| `all_ineligible` | `[]` |
| `k_gt_eligible` (`N=16`, `2` eligible, `k=5`) | `[7, 3]` |
| `exact_dup` (smallest-ID deterministic tie break) | `[4, 9, 12]` |
| `zero_query` (smallest-ID eligible rows) | `[3, 7]` |

### #5 (High) — Real cgroup v2 Memory–Latency Crossover Sweep (`100k × 384`, `153.60 MB` `btrfs`, `0` Swap)
Every point achieved `10 / 10` exact FP64 winners:

| `MemoryMax` | `direct_fp32_mmap` `p95` (`read_bytes`) | `fused_c_int4_pread` `p95` (`read_bytes`) | Winner |
| --- | ---: | ---: | --- |
| `80M` | `47.97 ms` (`1,563.6 MB`) | **`23.66 ms`** (`1.6 MB`) | **`FUSED_INT4`** (`2.03×`) |
| `96M` | `50.70 ms` (`1,563.9 MB`) | **`24.48 ms`** (`1.6 MB`) | **`FUSED_INT4`** (`2.07×`) |
| `128M` | `56.95 ms` (`1,144.2 MB`) | **`23.93 ms`** (`1.6 MB`) | **`FUSED_INT4`** (`2.38×`) |
| `160M` | `46.10 ms` (`364.1 MB`) | **`24.53 ms`** (`1.6 MB`) | **`FUSED_INT4`** (`1.88×`) |
| `192M` | `28.13 ms` (`153.6 MB`) | **`23.47 ms`** (`1.6 MB`) | **`FUSED_INT4`** (`1.20×`) |
| `256M` | **`27.42 ms`** (`153.6 MB`) | `29.51 ms` (`1.6 MB`) | **`FP32_MMAP`** (`1.08×`) |

**Mathematical crossover:** `fused_c_int4_pread` dominates everywhere below `corpus_bytes (153.6 MB) + runtime_RSS (~38 MB) ≈ 192 MB`, with `read_bytes` flat at **`1.6 MB`** across the entire sweep. Above `192M`, `direct_fp32_mmap` stops reclaiming page cache (`153.6 MB` single cold pass) and overtakes `fused_c_int4_pread` by `256M`.

## Remaining Open Item
- `#6` (High): Real-world corpus retrieval under constrained memory (deferred pending external corpus staging).
