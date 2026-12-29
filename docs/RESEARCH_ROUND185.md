# Research Round 185 — Normalized Refusals, Counter Parity, Triplet-Correlation Counterexample, and Deconfounded Randomized Routing

**Review baseline:** `1473bf9`  
**Parent repo commit:** `e7d857e83611926b62a17daf8293b75707978dda`  
**Worker:** `round185_worker.py` (`AuthBoundCompactCacheV185`, `evaluate_concurrent_v185`, `select_protected_score_merged_v185`)

## Phase 1 — Critical Engineering (`#1`–`#4`, `research_round185_phase1.py`)
- **`#1` All refusal paths normalized:** `stale_mv`, `wrong_store`, `bad_gen`, and `stale_ar` all return exact `(-1, -1, -1, [], reason)`. `all_refusals_normalized=True`.
- **`#2` Concurrent availability validator:** `evaluate_concurrent_v185` rejects `0`-success runs, unexpected refusals, and missing counts. `ok=True`.
- **`#3` Exact counter parity:** `y_cache_loads - y_cache_evictions == len(_y_cache)` and `store_id_map_len == slice_cache_len <= 2`. `ok=True`.
- **`#4` Actual protected selector tested:** `select_protected_score_merged_v185` verified directly across **`1,200/1,200` checks** (`200` queries × `p in {0,3,5,7,8,10}`, with injected exact ties), **`0` mismatches**.

## Phase 2 — Triplet-Correlation Counterexample (`#5`–`#9`, `research_round185_phase2.py`)
Reproduces the exact non-monotonic cluster-multiplicity counterexample (`d=384, s=0.65, rho=0.85, N=999,999, k=3`):
- `g = 1` (independent competitors): **`0.967954`** (`96.80%`)
- **`g = 3` (independent triplets of identical copies):** **`0.796524`** (`79.65%` — **worse than i.i.d.**)
- `g = N` (one completely correlated group): **`0.999999`** (`99.9999%` — **better than i.i.d.**)

Direct GPU Monte Carlo verification (`s=0.63, N=99,999, 400` trials):
- `g=1`: `pred=0.9981`, `emp=1.0000` (`err=0.0019`)
- **`g=3`**: **`pred=0.9233`, `emp=0.9300` (`err=0.0067`)**
- `g=N`: `pred=1.0000`, `emp=1.0000` (`err=0.0000`)

## Phase 3 — Deconfounded Randomized `M=6` Routing (`#10`–`#12`, `research_round185_phase3.py`)
Randomized execution order (`rng.permutation`) on EVERY session across `32 / 64 / 128 MiB` (`density=0.25`, **`1,200/1,200` verified outputs, `0` mismatches**):

| Budget | `avx512` | `persistent` | `M=4` | `M=6` | `M6 - avx` (same kernel) | `M6 - avx` (cache hit) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `32 MiB` | `376.18` | `845.66` | `414.88` | `379.53` | `+3.35 ms` (`n=200`) | `0.00 ms` (`n=0`) |
| `64 MiB` | `363.49` | `689.25` | `374.36` | `369.01` | `+5.52 ms` (`n=200`) | `0.00 ms` (`n=0`) |
| `128 MiB` | `515.34` | `592.36` | **`499.47`** | **`506.48`** | `+4.89 ms` (`n=24`) | **`-13.75 ms` (`n=176`)** |

**Confound confirmed:** the apparent Round 184 `M=6` win at `32 / 64 MiB` was execution-order bias (both arms ran AVX-512). Once randomized, `same_kernel` deltas collapse to `+3.35..+5.52 ms` of dispatch overhead, and genuine cache speedup only appears at `128 MiB` (`-13.75 ms` on `176` cache-hit sessions).

## Formal Untouched Confirmation Gate — BEIR `arguana` (`research_round185_arguana_gate.py`)
Completely untouched 5th BEIR corpus (`8,674` docs, **`1,406` test queries**, **`mean_baseline = 789.20 >= 500`**), evaluated using the actual worker selector `select_protected_score_merged_v185` (`5` fresh partition seeds at `frac_active=0.65`):

| `p` | Mean Lost / Baseline | `ub95` mean | `ub95` max | `< 5%` | Dormant `Hit@10` | `nDCG@10` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0` | `86.60 / 789.20` | `0.1294` | `0.1507` | `0/5` | `0.7555` | **`0.3698`** |
| `5` | `83.00 / 789.20` | `0.1245` | `0.1467` | `0/5` | `0.7430` | `0.3693` |
| `7` | `58.60 / 789.20` | `0.0912` | `0.1044` | `0/5` | `0.6634` | `0.3657` |
| **`8`** | **`39.60 / 789.20`** | **`0.0647`** | **`0.0730`** | **`0/5` (FAIL)** | `0.5442` | `0.3553` |
| **`9`** | **`18.80 / 789.20`** | **`0.0346`** | **`0.0421`** | **`5/5` (PASS)** | `0.2795` | `0.3202` |
| `10` | `0.00 / 789.20` | `0.0038` | `0.0039` | `5/5` | `0.0000` | `0.3135` |

- **Gate verdict: `p8_gate_passed = False`.** On untouched `arguana` (where relevant counter-arguments sit closely in similarity), **`p=8` fails `0/5` seeds (`ub95=6.47%`)**, whereas **`p=9` passes `5/5` seeds (`ub95_max=4.21%`)** at the cost of lower dormant recall (`27.95%`). Do **not** adopt `p=8` as a universal `<5%` default.

## Artifact Checksums
- `runs_v3/research_round185_phase1/results.json`: `9d2b31bc9b78dc6e5f990f7c4629884b26e7a5e42a75e447e4379b71f56b78ab`
- `runs_v3/research_round185_phase2/results.json`: `91c5611a3a12beade4a3c8f3208ae97c367d0c8f536562c37f57f2574867878c`
- `runs_v3/research_round185_phase3/results.json`: `fed061041cc21f223b0060b1fbdf392acf5ffba62e3a1352f1e253b182d55f8d`
- `runs_v3/research_round185_arguana_gate/results.json`: `9a10fee99bb93a3fce2d8a405f4059f68f4cf79b482f06bb9fa56bde73872d7b`

## Status
Round 185 Phases 1–3 complete and manifest-verified. Keep autonomous permanent writes and shared production serving in shadow mode pending independent review.
