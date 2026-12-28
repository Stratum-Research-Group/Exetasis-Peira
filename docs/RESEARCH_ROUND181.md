# Research Round 181 — True LRU Eviction, Complete Validator, and 5-Arm Allocation-vs-Presentation Ablation

**Review baseline:** `afa3ccb`  
**Parent repo commit:** `45fc876d5609f906083a437db93f0353529ee5a7`  
**Unit tests:** `60/60 OK` (`test_manifold_v1`, `test_manifold_v2`)

## Summary of Fixes & Results

### 1. True LRU Eviction, Strict Integer `expected_gen`, and Byte Budget (`#1`, `research_round181.py`)
`AuthBoundCompactCacheV181` promotes matching keys via `move_to_end` on **both** `_membership_cache` and `_channel_slice_cache` hits, validates `expected_gen` with `_require_strict_int`, and enforces optional `max_bytes`:
- Access sequence `1 -> 2 -> 1 -> 3` with `max_entries=2`:
  - `retained_membership_versions = [1, 3]` (previously `[2, 3]`)
  - `retained_slice_versions = [1, 3]` (previously `[2, 3]`)
- Fractional `expected_gen=1.5`: refused with **`invalid_expected_gen`** and zero returned IDs.
- Byte-budget check (`max_bytes=1`): evicted cleanly down to `1` slice.

### 2. Complete Authority, Revision, Combined-ID & Refusal-Reason Validator (`#2`, `research_round181.py`)
`evaluate_migration_metrics_v181` validates exact refusal reasons (`reason == exp_reason`), `got_ar == exp_ar`, `got_revs == exp_revs`, and `got_comb == exp_comb`:
- Clean `100/100`: `passed=True`.
- Wrong refusal reason: **rejected** (`wrong_refusal_reason_errors=1`).
- Wrong `auth_rev` and fact revisions: **rejected** (`rev_errors=1`).

### 3. 5-Arm Allocation vs Presentation-Order Ablation (`#6`, `research_round181_part2.py`)
Evaluated on BEIR SciFact (`n=1,109` queries):

| Arm | Mean `k_D` | Merge by Score | `H_A` | `H_D` | `nDCG@10` |
| --- | ---: | --- | ---: | ---: | ---: |
| `A_fixed_7_3_active_first` | 3.00 | No | 606 | 335 | 0.5355 |
| `B_adaptive_active_first` | 2.95 | No | 604 | 326 | 0.5406 |
| **`C_fixed_7_3_score_merged`** | **3.00** | **Yes** | **606** | **335** | **`0.6575`** |
| `D_adaptive_score_merged` | 2.95 | Yes | 604 | 326 | 0.6553 |
| `E_randomized_score_merged` | 2.95 | Yes | 602 | 329 | 0.6547 |

Paired 95% bootstrap CIs:
- **`B - A` (active-first):** `+0.00508`, CI `[+0.00310, +0.00705]` — **confirms the Round 180 gain came from presentation order** (moving dormant results from slot 8 up to slot 6).
- **`D - C` (score-merged):** **`-0.00216`**, CI **`[-0.00401, -0.00041]`** — once score-merged, **fixed `7+3` significantly outperforms the adaptive margin controller**, and score-merging adds `+0.1220` nDCG@10 (`0.5355 -> 0.6575`).
- **`D - E` (vs randomized matched allocation):** `+0.00064`, CI `[-0.00267, +0.00427]`.

### 4. Critical Population Interference Surface `N_critical(rho, k_D)` (`#5`, `research_round181_part3.py`)
Evaluated across `n_dor_queries=271`, `N in {100k, 250k, 500k, 750k, 1M}`, `rho in {0.50, 0.70, 0.90, 0.95}`, and `k_D in {2, 3, 4, 5}` for the threshold `H_D < 0.40` (`elapsed_s=29.382s`):

| `rho` | `k_D=2` | `k_D=3` | `k_D=4` | `k_D=5` |
| ---: | ---: | ---: | ---: | ---: |
| 0.50 | `None` | `None` | `None` | `None` |
| 0.70 | `None` | `None` | `None` | `None` |
| 0.90 | `250,000` | `500,000` | `750,000` | `1,000,000` |
| 0.95 | `250,000` | `500,000` | `500,000` | `500,000` |

At `rho=0.50`, `H_D` stays constant through `1M` vectors (`0.4502..0.5756`). At `rho=0.70`, `H_D` degrades mildly (`k_D=2: 0.4502 -> 0.4354`) without crossing `0.40`. At `rho=0.90`, `N_critical` shifts cleanly upward with `k_D` (`250k -> 500k -> 750k -> 1M`). At `rho=0.95`, `k_D=3,4,5` all cross `0.40` by `500k`.

### 5. Cumulative Computational Regret `R_T` (`#7`, `research_round181_part4.py`)
Evaluated across `n_tasks=45` (`oracle_total_ms=360.68`, `elapsed_s=2.213s`):

| Policy | Cumulative Regret `R_T` (ms) |
| --- | ---: |
| `always_rebuilt_fp32` | `292.92` |
| `always_avx512` | `254.13` |
| `linear_router` | `151.05` |
| **`persistent_fp32`** | **`32.87`** |

`persistent_fp32` cuts cumulative regret by `87.1%` vs `always_avx512` and `78.2%` vs `linear_router`.

### 6. Concurrent Multi-Store Migration & Authorization (`#3`, `research_round181_part5.py`)
Two independent stores (`store-A` / `S-A` and `store-B` / `S-B`) hammered simultaneously by `8` reader threads (`640` concurrent reads) and `2` writer threads executing live revocation of winning fact `0`, membership migrations `mv=1 -> 2 -> 3`, and checkpoint generation bump `gen=1 -> 2` on a shared `AuthBoundCompactCacheV181(max_entries=2)`:
- `writer_errors = []`, `n_ok = 640`, `n_refused = 0`
- `disclosures = 0`, `cross_store_mismatch = 0`, `gen_mismatch = 0`, `mv_mismatch = 0`, `ar_floor_viol = 0`
- `retained_membership_count = 2`, `retained_slice_count = 2`
- `post_migration_validator`: `passed = True`, `I = 1.0`, `A = 1.0`, `R = 1.0` (cross-store mismatch and stale `mv=1` refused with empty IDs).

### 7. Independent Active-Relevance Tolerance (`#4`, `research_round181_part6.py`)
Score-merged `10+0`..`6+4` evaluated on full BEIR NFCorpus and SciFact (offline `all-MiniLM-L6-v2`):

| Dataset | Policy | Active Hits | Lost vs `10+0` | Clopper-Pearson `ub95` | Dormant Hits (`Hit@10`) | `nDCG@10` (`Δ` vs `10+0`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| NFCorpus | `10+0` | 2,104 | 0 | 0.0014 | 0 (0.00%) | 0.2697 (+0.0000) |
| NFCorpus | `9+1` | 2,067 | 37 | 0.0231 | 1,091 (37.66%) | 0.3054 (+0.0357) |
| NFCorpus | `8+2` | 2,019 | 85 | 0.0482 | 1,325 (45.74%) | 0.3122 (+0.0424) |
| NFCorpus | `7+3` | 1,982 | 122 | 0.0671 | 1,463 (50.50%) | **0.3155 (+0.0457)** |
| NFCorpus | `6+4` | 1,950 | 154 | 0.0832 | 1,541 (53.19%) | 0.3155 (+0.0457) |
| SciFact | `10+0` | 611 | 0 | 0.0049 | 0 (0.00%) | 0.4452 (+0.0000) |
| SciFact | `9+1` | 601 | 10 | 0.0276 | 274 (63.87%) | 0.6339 (+0.1887) |
| SciFact | `8+2` | 593 | 18 | 0.0434 | 322 (75.06%) | 0.6526 (+0.2075) |
| SciFact | `7+3` | 592 | 19 | 0.0453 | 337 (78.55%) | **0.6562 (+0.2111)** |
| SciFact | `6+4` | 580 | 31 | 0.0679 | 343 (79.95%) | 0.6541 (+0.2089) |

None of the non-trivial dual-channel allocations satisfy a strict `1%` active-relevance displacement bound; `8+2` stays under `5%` on both datasets (`ub95 = 4.82%` NFCorpus, `4.34%` SciFact), and `7+3` peaks on `nDCG@10` on both datasets.

### 8. Persistent Compact FP32 Cache Under Realistic Constraints (`#8`, `research_round181_part7.py`)
`150` sessions per scenario, `32 MiB` bounded LRU cache, randomized arm execution order, changing authorization lifetimes `L_auth in {1, 5, 25}`, and **7,380/7,380 verified ordered method outputs (`0` mismatches)**:

| Density | `L_auth` | Rebuilt FP32 | Persistent FP32 LRU (hits/reb) | AVX-512 INT8 | Persist / AVX |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 10% | 1 | 228.8 ms | 246.1 ms (0/150) | **198.7 ms** | `0.81x` |
| 10% | 5 | 221.6 ms | **96.3 ms** (120/30) | 178.8 ms | **`1.86x`** |
| 10% | 25 | 221.0 ms | **69.0 ms** (144/6) | 178.5 ms | **`2.59x`** |
| 25% | 1 | 692.1 ms | 718.4 ms (0/150) | **462.4 ms** | `0.64x` |
| 25% | 5 | 649.2 ms | **314.6 ms** (120/30) | 445.0 ms | **`1.42x`** |
| 25% | 25 | 617.7 ms | **226.7 ms** (144/6) | 430.4 ms | **`1.90x`** |

## Artifact Checksums
- `runs_v3/research_round181/results.json`: `2da3af59e192f0e263a334f6399586fdf704c1842ac331c0a396878b3d3fc0cf`
- `runs_v3/research_round181_part2/results.json`: `32918624e3106155a79c1cd0f088d205b314038a5d95a7f95c7dc3dd18a5c39d`
- `runs_v3/research_round181_part3/results.json`: `0ae1f307730d81bd92d77788e65804a2a9d8d35512f31a3f1c9cde3b3ba8ad6a`
- `runs_v3/research_round181_part4/results.json`: `f37d6d409d62554ed7b4668ee9427dc3f506fe1d8c4cf9712d5105077c2bbab8`
- `runs_v3/research_round181_part5/results.json`: `e6e6985facc616f03d37e41c46bfd6b6feaac697589311803c6d6f102c20a33b`
- `runs_v3/research_round181_part6/results.json`: `073d7b9f8892f04f023410ec48e43e171a18afa3f407840e6da01b52fc1354c7`
- `runs_v3/research_round181_part7/results.json`: `281db654b6943a5d9ee5caf6fdf1b06e35d51c1b810cedbff209e769102dd0b2`

## Status
All eight Round 181 investigations (`#1`–`#8`) are implemented, executed, and manifest-verified. Keep autonomous permanent writes and shared production serving in shadow mode pending independent review of Round 181.
