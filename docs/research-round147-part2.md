# Research Round 147 (Part 2) — 5-Repetition Paired `MemoryMax` Crossover Curve

Completing Round 147 item `#4` from review **`6bdaa19`** (parent commit **`b51db316ca0547d5ef2b66d303934ec44e3d2b0e`**).

## Artifacts & Verification
- **Script:** `research_round147_part2.py` (SHA-256 verified below in commit)
- **Results:** `runs_v3/research_round147_part2/results.json` (SHA-256: `2bec47b832ac9af65eb6eec362a5f6801c1886a75cd83d5d019caf8a56e570ab`)
- **Manifest check:** `sha256sum -c MANIFEST.sha256` -> `results.json: OK`
- **Overall:** `all_ok: true` (script exits non-zero on any failure) — `16.88 s` (`OPENBLAS_NUM_THREADS=2`, Linux `btrfs`, `systemd-run --user --scope -p MemorySwapMax=0`, `5` randomized paired repetitions per cap)

## Results Summary (`100,000 × 384`, `146.48 MiB` Corpus, `10` Queries/Run, `100%` Exact FP64 Winners)

| `MemoryMax` | `direct_fp32_mmap` `p95` ms (mean ± SD) | `direct_fp32_mmap` `read_bytes` MB (mean ± SD) | `fused_c_int4_pread` `p95` ms (mean ± SD) | `fused_c_int4_pread` `read_bytes` MB | `p95` Speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| `144M` | `58.52 ± 10.53` | `808.1 ± 59.7` | **`26.02 ± 1.04`** | **`1.6`** | **`2.25×`** |
| `160M` | `41.63 ± 2.83` | `311.1 ± 51.5` | **`25.51 ± 1.72`** | **`1.6`** | **`1.63×`** |
| `176M` | `28.39 ± 1.55` | `153.6 ± 0.0` | **`25.33 ± 1.23`** | **`1.6`** | **`1.12×`** |
| `192M` | `27.83 ± 0.41` | `153.6 ± 0.0` | **`24.32 ± 0.31`** | **`1.6`** | **`1.14×`** |
| `256M` | `28.30 ± 1.03` | `153.6 ± 0.0` | **`25.64 ± 1.68`** | **`1.6`** | **`1.10×`** |

**Confirmed findings:**
- Reclaim step is rock-solid between **`160M` and `176M`** (`311.1 ± 51.5 MB → 153.6 ± 0.0 MB`), confirming the tightened overhead bracket **`13.516 < H ≤ 29.516 MiB`**.
- `fused_c_int4_pread` latency stays nearly flat (`24.32–26.02 ms` `p95`) with **`1.6 MB`** backing reads across all `25` runs, outperforming cold-evicted `direct_fp32_mmap` at every cap tested from `144M` through `256M`.

## Remaining Open Item
- R146 `#6` (High): Real-world corpus retrieval under physical memory constraints (pending external corpus staging).
