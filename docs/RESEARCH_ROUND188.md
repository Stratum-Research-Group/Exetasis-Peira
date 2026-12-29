# Research Round 188 — 64k Live Score-Merged Concurrency, Backing-Allocation Audit, `k=16,384` Asymptotic Law, and Memoized Live Serving

**Review baseline:** `f229a5e`  
**Parent repo commit:** `13689016208afcd7127eb9d8f37d2177e8f2e422`  
**Worker:** `round186_worker.py` (`AuthBoundCompactCacheV186`, `evaluate_concurrent_v186`, `evaluate_migration_metrics_v186`, `select_protected_score_merged_v186`)

## Phase 1 — Critical Engineering (`#1`–`#5`, `research_round188_phase1.py`)
- **`#1` Corrupted-response rejection:** corrupted IDs (`got_comb=[99,10]`), generation (`got_gen=99`), and revisions (`got_revs=[99,0]`) are all rejected by `evaluate_migration_metrics_v186`. `ok=True`.
- **`#2`–`#3` 64,000 live `score_merged=True` concurrent reads + mid-flight revocation of winning fact `2`:** `8` reader threads × `8,000` reads across two independent stores: **`n_ok=64,000/64,000`, `disclosures=0`, `oracle_errors=0`**, `elapsed_s=40.951s`.
- **`#4` Backing-allocation & alias/view audit:** `_backing_buffer_bytes` walks `arr.base` to deduplicate shared buffers and reports exact **`256 B`** vs naive view sum `128 B`. `ok=True`.
- **`#5` Protected selector authorization & global-ID check:** `200/200` randomized masked queries match `oracle_protected_score_merged_v186` with **`0` mismatches**.

## Phase 2 — Asymptotic Law & Global Multiplicity (`#6`, `#7`, `#9`; `research_round188_phase2.py`)
- **`#6` Large-depth asymptotic crossover law through `k = 16,384` (`λ*(k) = k + 0.3375 sqrt(k) + o(sqrt(k))`, `P_surv -> e^{-1} = 0.367879`):**

| `k` | `λ*(k)` | `(λ* - k) / sqrt(k)` | `P_surv(λ*)` | `|P_surv - e^{-1}|` |
| ---: | ---: | ---: | ---: | ---: |
| `3` | `3.6204` | `0.35817` | `0.299155` | `0.068724` |
| `10` | `11.1027` | `0.34870` | `0.329470` | `0.038409` |
| `32` | `33.9440` | `0.34366` | `0.346196` | `0.021684` |
| `128` | `131.8526` | `0.34053` | `0.356972` | `0.010908` |
| `512` | `519.6705` | `0.33899` | `0.362409` | `0.005470` |
| `2,048` | `2,063.3066` | `0.33823` | `0.365140` | `0.002739` |
| `8,192` | `8,222.5789` | `0.33785` | `0.366509` | `0.001371` |
| **`16,384`** | **`16,427.2309`** | **`0.33774`** | **`0.366910`** | **`0.000969`** |

- **`#9` Heavy-tailed clusters (`mean_g=2.10`, `λ=1.5`, `50k` draws):** `heavy_tailed_surv=0.7998` vs `uniform_triplets=0.6062`.

## Phase 3 — Authenticated Live `Y`-Cached Serving (`#15`, `research_round188_phase3.py`)
`500` live authenticated `score_merged=True` queries, **`0` mismatches**, `y_cache_loads=1`, `y_cache_hits=499`:
- **Memoized `AuthBoundCompactCacheV186`:** **`324.71 ms`** (`p50=0.643 ms`)
- **Unmemoized `AuthBoundCompactCacheV183`:** `437.09 ms` (`p50=0.861 ms`)
- **Speedup:** **`1.346×`**

## Follow-Up — `#10` Multi-Centroid PGF & `#11` ArguAna `p=9` 10-Seed Tie Audit (`research_round188_part4.py`)
- **`#11` ArguAna (`1,406` queries, `10` fresh seeds, actual worker selector `select_protected_score_merged_v186`):**
  - Exact rank-10 boundary ties (`|s_10 - s_11| < 1e-6`): **`22`** (all deterministically resolved).
  - **`p=9`:** `ub95_mean=0.0318`, **`ub95_max=0.0401`**, **`<5% = 10/10`**, `dor=0.2877`.
- **`#10` 3-domain overlapping semantic clusters (`[(30k, 0.72), (15k, 0.84), (5k, 0.90)]`, `250` GPU trials):**
  - **`pgf_pred = 0.9338`**, **`gpu_emp = 0.9240`**, **`abs_err = 0.0098`**.

## Artifact Checksums
- `runs_v3/research_round188_phase1/results.json`: `a456ca331334f0b5767de72a526f0f8fed8ca0381771b9b6f5c5cc6befbe8884`
- `runs_v3/research_round188_phase2/results.json`: `52eb169cafbf14d5b4e76ed2fdb90c1841e9efa583b85e684a6f50cdd7365674`
- `runs_v3/research_round188_phase3/results.json`: `b5ff49df875edf7ee00e6b00f56981244a20640296334ff7ade906f015ecc9d7`
- `runs_v3/research_round188_part4/results.json`: `83243cdf4e6fcc597809a289484fa42a826286bf763b5b3487aab818d63b8540`

## Status
Round 188 Phases 1–3 complete and manifest-verified. Keep autonomous permanent writes and shared production serving in shadow mode pending independent review of Round 188.
