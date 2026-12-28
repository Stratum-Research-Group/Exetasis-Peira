# Research Round 177 — Fixed 57,638-Doc FiQA Live Benchmark, Exact Sample-Overlap Audit, Targeted Winner Revocation, and Concurrent Channel Migration

**Review baseline:** `3a1e843` (`3a1e8436d01dfaa5fee63f218f720d866121e9d1`)  
**Parent repo commit:** `22473fe37faf8ecf215b35b8c3122b8c899a3b73`

## Summary of Results

### 1. Exact Sample-Overlap Audit (`#2`, `research_round177.py`)
Reconstructed exact query-ID sets for Rounds 173–176:
- `r176_vs_r173 = 472`
- `r176_vs_r174 = 497`
- **`r176_vs_r173_union_r174 = 827`** (exact match to reviewer's independent estimate!)
- `r176_vs_r175 = 450`
- Strictly disjoint fresh pool (zero ID or normalized-text overlap with `test`, `dev`, `R173`, `R174`, `R175`): **`1,147` queries**.

### 2. Fixed 57,638-Doc FiQA Corpus & `8+2` vs `7+3` Comparison (`#1`, `#5`, `#6`, `research_round177.py`)
Used **all `57,638` FiQA documents** with a frozen deterministic 70/30 active/dormant split independent of relevance labels (`n_act=298`, `n_with_act=978`, `n_dor=628`):

| Policy (`total_k=10`) | Active ID Loss | Active Hit@10 | Lost Rel Active Docs | Dormant Hit@10 | Overall nDCG@10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `dual_8_2` | 0/298 | 564/978 | 53 | 275/628 (0.4379) | 0.3076 |
| `dual_7_3` | 0/298 | 546/978 | 89 | 310/628 (0.4936) | 0.3105 |

- **Paired `nDCG@10(7+3 - 8+2)`:** **`+0.00287`**, 95% bootstrap CI **`[+0.00031, +0.00534]`** (strictly positive!).
- **Targeted live winner revocation (`#3`):** `5/5` queries revoked actual returned top-1 active and dormant winners and verified immediate exclusion (`oracle_mismatches = 0`).
- **Gate separation (`#6`):** `execution_ok=True`, `correctness_ok=True`, `adoption_7_3_gate_passed=False` (honestly `False` because `n_act=298` is 1 short of `299`!).

### 3. Concurrent Generation Bump & Channel-Membership Migration (`#4`, `research_round177_part2.py`)
`1,600` concurrent `query_dual_channel_atomic` reader calls overlapping `25` permission/channel migrations and periodic checkpoint generation bumps:
- `dups_across_channels = 0`
- `mixed_gen_errs = 0`
- `exceptions = 0`
- `cache_hits = 1,562`, `cache_rebuilds = 12`

## Artifact Checksums
- `runs_v3/research_round177/results.json`: `ccaa7ddc1fd2813c22bc1dae51fd477a8dd1f28e421915fd1389021eb720c654`
- `runs_v3/research_round177_part2/results.json`: `4c10436be50c1214c843415abec694d59d33c0385f890b03c9c622fd066e0f34`
- `runs_v3/research_round177_part3/results.json`: `cebdcd45e514ed1e56500d05d0132d1aba3ff3cb4edefb9d993ccf15cbb2387d`
- `runs_v3/research_round177_part4/results.json`: `2c6995d97e4e9213430ff9264e34de91cdd8f705c26ee39659e5d75ca6253211`

### 4. Same-Process Memory Accounting Reconciliation (`#7`, `research_round177_part3.py`)
Ran inside `systemd-run --user --scope -p MemoryMax=128M -p MemorySwapMax=0` (`parity_ok=True`):

| Stage | `ru_maxrss_self` | `ru_maxrss_children` | `VmHWM` | `cgroup memory.peak` |
| --- | ---: | ---: | ---: | ---: |
| `before_imports` | 1,078.97 MB | 0.00 MB | 20,384 kB | 9,900,032 B |
| `after_numpy_and_worker_imports` | 1,078.97 MB | 0.00 MB | 36,380 kB | 19,329,024 B |
| `after_gcc_compile` | 1,078.97 MB | 121.58 MB | 36,400 kB | 105,811,968 B |
| `after_mmap` | 1,078.97 MB | 121.58 MB | 36,448 kB | 105,811,968 B |
| `after_scoring` | 1,078.97 MB | 121.58 MB | 143,764 kB | 105,811,968 B |
| `after_ref_check` | 1,078.97 MB | 121.58 MB | 151,160 kB | 105,811,968 B |

`ru_maxrss_self` is already `1,078.97 MB` at `before_imports` (inherited from the parent process across fork/exec), while the true cgroup v2 `memory.peak` inside the `128 MiB` scope is `105,811,968 B` (~100.9 MiB, dominated by the `gcc` child process at `121.58 MB`).

### 5. Out-of-Sample Adaptive Routing (`#8`, `research_round177_part4.py`)
Evaluated frozen rule (`L <= 2 -> avx512`, `L >= 3 -> compact_fp32`) on fresh held-out `Q[200:360]` (`304/304` exact ordered checks):
- `dens=0.10`: `always_fp32=33.30 ms`, `always_avx512=37.58 ms`, **`routed=31.88 ms`** (**`regret=-1.42 ms`**, `beats_both=True`, `p99=5.326 ms`).
- `dens=0.25`: `always_fp32=94.84 ms`, `always_avx512=77.97 ms`, **`routed=75.69 ms`** (**`regret=-2.28 ms`**, `beats_both=True`, `p99=5.716 ms`).

## Open Items
- All eight Round 177 investigations now have committed results and verified manifests.
- Keep autonomous permanent writes and shared production serving in shadow mode pending independent review of Round 177.
