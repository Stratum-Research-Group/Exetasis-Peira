# Research Round 146 (Part 2) — Actual Masked C Top-k Edges & Fine `MemoryMax` Crossover Bracket

Completing Round 146 items `#4` and `#5` from review **`c437c03`** (parent commit **`dc2dd78aabbcb7e6a1e79c18e030cec2a5912b93`**).

## Artifacts & Verification
- **Script:** `research_round146_part2.py` (SHA-256: `8b3a13d3c24bf343bc6a48eae118afab735770fae56b1fe535d1b710f245d1ab`)
- **Results:** `runs_v3/research_round146_part2/results.json` (SHA-256: `4e5fa5ede9297bb49f61849e639bee2c19270f990383592ea5334d390190615d`)
- **Manifest check:** `sha256sum -c MANIFEST.sha256` -> `results.json: OK`
- **Overall:** `all_ok: true` (script exits non-zero on any failure) — `4.53 s` (`OPENBLAS_NUM_THREADS=2`, Linux `btrfs`, `systemd-run --user --scope -p MemorySwapMax=0`, `gcc -O3 -march=native`)

## Results Summary

### #4 (High) — Actual Compiled Masked C INT4 Edge Cases (`ok: true`)
Tested directly through `fused_int4_dot_norm_f64_masked`:
| Edge Case | Returned IDs |
| --- | --- |
| `all_ineligible` | `[]` |
| `k_gt_eligible` (`N=16`, `2` eligible, `k=5`) | `[7, 3]` |
| `exact_dup` (deterministic smallest-ID tie break) | `[4, 9, 12]` |
| `zero_query` (deterministic smallest-ID eligible rows) | `[3, 7]` |

### #5 (High) — Fine `MemoryMax` Crossover Bracket (`100k × 384`, `146.48 MiB` Corpus, `0` Swap)
Every point achieved `10 / 10` exact FP64 winners:

| `MemoryMax` | `direct_fp32_mmap` `p95` (`read_bytes`) | `fused_c_int4_pread` `p95` (`read_bytes`) | Winner |
| --- | ---: | ---: | --- |
| `160M` | `39.95 ms` (`265.1 MB`) | **`24.92 ms`** (`1.6 MB`) | **`FUSED_INT4`** |
| `176M` | `28.39 ms` (`153.6 MB`) | **`24.64 ms`** (`1.6 MB`) | **`FUSED_INT4`** |
| `192M` | `28.65 ms` (`153.6 MB`) | **`28.02 ms`** (`1.6 MB`) | **`FUSED_INT4`** |
| `208M` | `27.21 ms` (`153.6 MB`) | **`25.38 ms`** (`1.6 MB`) | **`FUSED_INT4`** |
| `224M` | `28.08 ms` (`153.6 MB`) | **`24.68 ms`** (`1.6 MB`) | **`FUSED_INT4`** |
| `256M` | `27.56 ms` (`153.6 MB`) | **`25.10 ms`** (`1.6 MB`) | **`FUSED_INT4`** |

**Tightened overhead bracket:** The page-cache reclaim step for `direct_fp32_mmap` occurs cleanly between **`160M` and `176M`** (`265.1 MB → 153.6 MB`), narrowing the implied overhead `H` in `C = 4Nd/2^20 + H` from `[13.52, 45.52] MiB` down to **`[13.52, 29.52] MiB`**.
