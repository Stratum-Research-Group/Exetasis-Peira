# Research Round 187 — `λ*` Multiplicity Phase Reversal, Scheduled Concurrency, External Byte Audit, and `M=4` vs `M=6` Separation

**Review baseline:** `3fe574e`  
**Parent repo commit:** `e846b7399d650ca219dc85acceb10f680cff745c`  
**Worker:** `round186_worker.py` (`AuthBoundCompactCacheV186`, `evaluate_concurrent_v186`)

## Phase 1 — Scheduled Concurrency & External Byte Audit (`research_round187_phase1.py`)
- **`#1` Scheduled barrier-synchronized concurrency** (`4` threads × `100` reads = `400`, validated end-to-end via `evaluate_concurrent_v186`): **`passed=True`, `n_ok=400/400`, `disclosures=0`**.
- **`#2` External full `vars(cache)` + `__slots__` ndarray walk:** **`normal = 1,280 / 1,280 B`**, **`max_bytes=1 = 0 / 0 B`**, `ok=True`.

## Phase 2 — Population-Dependent Multiplicity Phase Reversal (`research_round187_phase2.py`)
Exact numerical solution of the Poisson rare-event crossover equation `e^{-λ} sum_{j<k} λ^j/j! = e^{-λ/k}`:

| Retrieval Depth `k` | Exact `λ*` | Survival at Crossover `e^{-λ*/k}` |
| ---: | ---: | ---: |
| `2` | `2.51286` | `0.2847` |
| **`3`** | **`3.62038`** | **`0.2992`** |
| `4` | `4.71081` | `0.3080` |
| `5` | `5.79043` | `0.3141` |
| `10` | `11.10270` | `0.3295` |

Exact binomial reversal at `d=384, s=0.65, rho=0.85, k=3`:
- `N = 999,999`: **`g=1 (0.9680) > g=3 (0.7965)`** (independent beats triplets)
- `N = 9,999,999`: **`g=1 (0.0338) < g=3 (0.1028)`** (triplets reverse and beat independent!)
- **Exact integer crossover (multiple of 3):** **`N = 5,304,627`** (matches the reviewer's `[5,304,624, 5,304,627]`).

## Phase 3 — Genuine `M=4` vs `M=6` Separation at `88 MiB` (`research_round187_phase3.py`)
At `density=0.25` (`slice_bytes ≈ 18.3 MiB`), `budget = 88 MiB` sits strictly between `4×` (`~73 MiB`) and `6×` (`~110 MiB`), forcing **`M=4` and `M=6` to diverge (`separated=True`, `400/400` verified outputs, `0` mismatches)**:

| Arm | `avx` | `build` | `hit` | Total Time |
| --- | ---: | ---: | ---: | ---: |
| `avx512` (winner) | `200` | `0` | `0` | **`428.78 ms`** |
| **`M=6`** | `200` | `0` | `0` | **`439.05 ms`** |
| `M=4` | `22` | `94` | `84` | `597.80 ms` |

`M=4` thrashes badly (`94` cold rebuilds vs `84` hits), making **`M=6` `158.75 ms` (`26.6%`) faster than `M=4`** inside the exact separation zone.

## Artifact Checksums
- `runs_v3/research_round187_phase1/results.json`: `e422a188728c290649404c4b12b6bf8b615199c14649f2ed6d9592b8d6fb1c86`
- `runs_v3/research_round187_phase2/results.json`: `e055625c7a293f533fb875b83905e063144bea48e5e789f34caa8f18450d6b86`
- `runs_v3/research_round187_phase3/results.json`: `6aafbb87295ef27ab85a7e038ded0397889f76dd606f894420ce9a6f86f80ec5`

## Status
Round 187 Phases 1–3 complete and manifest-verified. Keep autonomous permanent writes and shared production serving in shadow mode pending independent review of Round 187.
