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

## Artifact Checksums
- `runs_v3/research_round181/results.json`: `2da3af59e192f0e263a334f6399586fdf704c1842ac331c0a396878b3d3fc0cf`
- `runs_v3/research_round181_part2/results.json`: `32918624e3106155a79c1cd0f088d205b314038a5d95a7f95c7dc3dd18a5c39d`

## Open Items
- Round 181 `#3` (concurrent multi-store migration/auth), `#4` (independent active-relevance tolerance), `#5` (critical population `N_critical(rho, k_D)` surface), `#7` (regret minimization), and `#8` (persistent cache under realistic constraints) remain open for follow-up.
- Keep autonomous permanent writes and shared production serving in shadow mode pending independent review of Round 181.
