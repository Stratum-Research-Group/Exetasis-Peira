# Research Round 145 (Part 3) — Out-of-Sample `307.2 MB` Crossover Validation

Testing the Part 2 crossover formula (`corpus_bytes + runtime_RSS`) out-of-sample at `2×` corpus scale (`200,000 × 384 = 307.20 MB` FP32 on real Linux `btrfs`, `MemorySwapMax=0`). External real-world corpus staging (SciFact/NFCorpus) remains open.

## Artifacts & Verification
- **Script:** `research_round145_part3.py` (SHA-256: `35ae4294c40312a6af501ecba77b796553d9a8de949c7c7475fe0384ca6a9540`)
- **Results:** `runs_v3/research_round145_part3/results.json` (SHA-256: `8e5c162b4138b46a68006b1d71e5d33fb0201f3ab56d7400dd45673b153e62f1`)
- **Manifest check:** `sha256sum -c MANIFEST.sha256` -> `results.json: OK`
- **Overall:** `all_ok: true` (script exits non-zero on any failure) — `16.04 s` (`OPENBLAS_NUM_THREADS=2`, Linux `btrfs`, `systemd-run --user --scope -p MemorySwapMax=0`)

## Results Summary (`200,000 × 384`, `307.20 MB` `btrfs`, `10` Queries, `10/10` Exact FP64 Winners at Every Cap)

Prediction from Part 2 (`153.6 MB` -> crossover `192M..256M`): at `307.2 MB`, page-cache reclaim stops right around **`307.2 + ~38 MB ≈ 345 MB`** (between **`256M` and `384M`**).

| `MemoryMax` | `direct_fp32_mmap` `p95` (`read_bytes`) | `fused_c_int4_pread` `p95` (`read_bytes`) | `p95` Winner |
| --- | ---: | ---: | --- |
| `128M` | `209.25 ms` (`3,099.1 MB`) | `217.55 ms` (`1.64 MB`, `p50 = 29.90 ms`) | `FP32_MMAP` (tail) |
| `192M` | `208.82 ms` (`3,041.8 MB`) | **`206.54 ms`** (`1.64 MB`) | **`FUSED_INT4`** |
| `256M` | `270.01 ms` (`1,944.7 MB`) | **`218.33 ms`** (`1.64 MB`) | **`FUSED_INT4`** |
| `384M` | **`105.75 ms`** (`307.2 MB`) | `206.33 ms` (`1.64 MB`) | **`FP32_MMAP`** |
| `512M` | **`99.80 ms`** (`307.2 MB`) | `230.37 ms` (`1.64 MB`) | **`FP32_MMAP`** |

**Key findings:**
1. The reclaim-threshold prediction hit the exact bucket: `direct_fp32_mmap` dropped from **`1,944.7 MB`** of `btrfs` reads at `256M` straight down to a single cold pass **`307.2 MB`** at `384M`.
2. `fused_c_int4_pread` kept backing I/O flat at **`1.64 MB`** across all five caps (**`1,890×` less I/O** than `3,099.1 MB` at `128M`), with median `p50 = 29.90 ms` at `128M` vs `182.27 ms` for `direct_fp32_mmap` (**`6.10×` faster median**).
