# Research Round 134 (Part 2) — 20-Run Isolated `btrfs` Storage Ablation (`#6`) & 120 Confirmed Crashes on `round134_worker.py`

Completes remaining Round 134 items from review commit `37031e8` against parent `a906bd1c3d0bf8d5615cf1fa702a1ce11ee1ee76`.

## Summary

- **Worker:** `round134_worker.py` (`worker_sha256`: `06fe86c9a206b3a252f59bf590acd40834d888a3586442f910e4aa5717bfcae5`).
- **Script:** `research_round134_part2.py` (`OPENBLAS_NUM_THREADS=2`, `62.51s`, `script_sha256`: `d773f2412020bef2dbe6cb5c4c58f83a4fc7c0799c0901542ef4ab63eeca07e2`).
- **Artifact:** `runs_v3/research_round134_part2/results.json` (`SHA-256: 9ccf2e4d7694dac3ded0d599eddd68e38aa0f398548c701e0071b2242ce066af`, `MANIFEST.sha256`: `results.json: OK`).

## #6 · High · 20 randomized paired runs on `btrfs` (`100k × 384`, fixed `k = 16`, `250/250` agree all cells)

| State & Policy | Median `p95` (ms) | Median `read_bytes` | Median major faults | Median calls |
|---|---:|---:|---:|---:|
| `evicted_mmap` | `0.819` | **`153,456,640 B`** | **`54`** | `0` |
| `evicted_orig` | `3.613` | **`22,978,560 B`** | `0` | `4,000` |
| **`evicted_sorted`** | **`3.455`** | `22,990,848 B` | `0` | `4,000` |
| `evicted_merged` | `3.700` | `22,978,560 B` | `0` | `3,995` |
| **`warm_mmap`** | **`0.033`** | `0 B` | `0` | `0` |
| `warm_orig` | `0.045` | `0 B` | `0` | `4,000` |
| `warm_sorted` | `0.051` | `0 B` | `0` | `4,000` |
| `warm_merged` | `0.073` | `0 B` | `0` | `3,995` |

**Exact causal attribution:** The **`6.68×`** reduction in physical backing-store reads (`22.98 MB` vs `153.46 MB`) comes from **`pread` avoiding `mmap` kernel readahead** — **not** from page merging, which eliminated only **5 of 4,000** calls (`3,995` vs `4,000`, matching Windows exactly). Under evicted reads, **sorted-only `pread`** (`3.455 ms`) beats both `orig` (`3.613 ms`) and `merged` (`3.700 ms`). Under warm cache (`0 B` read), `mmap` wins (`0.033 ms`).

## #1 & #2 · Critical · 120 confirmed crashes directly on `round134_worker.py`

| Cut | Actual crashes | Passed | `ok` |
|---|---:|---:|---|
| `after_stage_saved` | **`30 / 30`** | **`30 / 30`** | **`True`** |
| `after_mem_replace` | **`30 / 30`** | **`30 / 30`** | **`True`** |
| `after_idx_save` | **`30 / 30`** | **`30 / 30`** | **`True`** |
| `after_journal` | **`30 / 30`** | **`30 / 30`** | **`True`** |

- **`total_actual_crashes`: `120 / 120`**, **`ok`: `True`** (every run reconciled cleanly with contending writer 2 on fact 1 and double retry of writer 1).
