# Research Round 186 — Zero-Discrepancy Byte Accounting, `g = k` Worst-Case Theorem, Imperfect Duplicates, and Build-vs-Hit Routing

**Review baseline:** `be11d25`  
**Parent repo commit:** `76d921e311303ce25ac67b7323fd657ff9434212`  
**Worker:** `round186_worker.py` (`AuthBoundCompactCacheV186`, `evaluate_concurrent_v186`, `oracle_protected_score_merged_v186`)

## Phase 1 — Critical Engineering (`#1`–`#4`, `research_round186_phase1.py`)
- **`#1` Strict concurrent availability validator (`evaluate_concurrent_v186`):** rejects negative counts, `bool`, `float`, out-of-range `min_availability`, and `scheduled=0`. `ok=True`.
- **`#2` Deep recursive physical byte parity:** **`normal = 1,024 / 1,024 B` (`discrepancy = 0 B`)** and **`max_bytes=1 = 0 / 0 B` (`discrepancy = 0 B`)**. `ok=True`.
- **`#3` Selector test sensitivity:** `select_protected_score_merged_v186` matches independent `oracle_protected_score_merged_v186` across **`1,500/1,500` checks (`0` mismatches)** including exact ties, and a deliberately broken selector (ignoring `A_prot`) is caught on **`584` mismatches**. `ok=True`.

## Phase 2 — Cluster Multiplicity `g` vs Retrieval Depth `k` & Imperfect Duplicates (`#5`–`#8`, `research_round186_phase2.py`)
- **Worst-case multiplicity theorem confirmed (`d=384, s=0.65, rho=0.85, N=1,000,000`):**

| Retrieval Depth `k` | Worst Multiplicity `g*` | Survival at `g*` | Survival at `g=1` (i.i.d.) |
| ---: | ---: | ---: | ---: |
| `1` | **`1`** | `0.5054` | `0.5054` |
| `3` | **`3`** | **`0.7965`** | `0.9680` |
| `5` | **`5`** | **`0.8724`** | `0.9993` |
| `10` | **`10`** | **`0.9340`** | `1.0000` |

Worst-case interference occurs **exact at `g = k`**: any single losing group fills all `k` slots (`max_bad_groups = 0`) while maximizing the number of independent groups `N / k`.

- **Imperfect duplicates (`g=k=3, N=99,999, 400` GPU trials):** the triplet penalty concentrates sharply near exact duplicates (`eta = 0.00..0.85 -> 0.9925..1.0000`, `eta = 0.95 -> 0.9800`, **`eta = 1.00 -> 0.9100`**).

## Phase 3 — Build-vs-Hit Randomized Routing (`#9`–`#12`, `research_round186_phase3.py`)
Randomized execution order on every session (**`1,200/1,200` verified outputs, `0` mismatches**, `density=0.25`):

| Budget | `avx512` | `persistent` | `M=6` | `M6` vs `avx` | `avx_fallback` (n / Δ) | `cache_build` (n / Δ) | `cache_hit` (n / Δ) |
| ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| `128 MiB` | `449.92` | `515.83` | `443.66` | `+1.39%` | `21 / -0.98 ms` | `71 / +99.06 ms` | `108 / -104.33 ms` |
| **`192 MiB`** | `430.27` | `386.29` | **`374.04`** | **`+13.07%`** | `21 / +3.06 ms` | `44 / +62.94 ms` | `135 / -122.22 ms` |
| **`256 MiB`** | `435.30` | `374.26` | **`355.27`** | **`+18.39%`** | `21 / +1.62 ms` | `37 / +51.20 ms` | `142 / -132.86 ms` |

At `128 MiB`, `M=6` is essentially breakeven (`+1.39%`, matching the reviewer's `1.72%`). Once the budget covers the hot working set (`192 / 256 MiB`), genuine cache hits decisively outweigh build costs (**`+13.07%` / `+18.39%`**, with `avx_fallback` deltas near zero).

## Artifact Checksums
- `runs_v3/research_round186_phase1/results.json`: `5b784d640fa36b6244caa3f3545da03ddf06a686e80bde8b72c24c3f073ba1fc`
- `runs_v3/research_round186_phase2/results.json`: `a49f3457b5e4edf8b3d5503c7ecbd82690bfa5dbe543c81c8938965a2406a114`
- `runs_v3/research_round186_phase3/results.json`: `fe9d31ce8187243d93251a9707e1ddaf97c56fd58497fc857df2fb8742dafb7`

## Status
Round 186 Phases 1–3 complete and manifest-verified. Keep autonomous permanent writes and shared production serving in shadow mode pending independent review of Round 186.
