# Research Round 184 — Normalized Refusal Contract, Bounded Metadata, Exact Capacity Crossings, PGF Multi-Topic Interference, and `M=6` Admission

**Review baseline:** `5049ac9`  
**Parent repo commit:** `33b2d6b710a02112c6c74bd19f0e52c7a38aeecc`  
**Worker:** `round184_worker.py` (`AuthBoundCompactCacheV184`, `evaluate_migration_metrics_v184`)

## Phase 1 — Critical Engineering (`#1`–`#3`, `#12`; `research_round184_phase1.py`)
- **`#1` Normalized live refusal contract:** stale membership refusal returns **`(-1, -1, -1, [], 'membership_ver_mismatch')`** and passes `evaluate_migration_metrics_v184` directly (`validator_passed=True`, `ok=True`).
- **`#2` Concurrent availability gate:** `0` ok / `200` refused explicitly **fails** (`all_refused_rejected=True`, `ok=True`).
- **`#3` Bounded auxiliary metadata:** across `32` membership rotations with `max_entries=2`, **`store_id_map_len=2`**, **`slice_cache_len=2`**, `y_cache_len=2` (previously `32` orphaned entries). `ok=True`.
- **`#12` Memoized committed-`Y` score merging:** `20` repeated live `score_merged=True` reads performed **`1` `.npz` load and `19` cache hits**; under `max_bytes=1`, retained **`0` total bytes** (including `_y_cache`). `ok=True`.

## Phase 2 — Mathematical Research (`#4`, `#7`, `#8`, `#9`; `research_round184_phase2.py`)
- **`#4` Independent `p=0` vs `global_top10`:** `200/200` trials, **`0` mismatches**.
- **`#7` Exact integer capacity crossings (`s=0.65`, `rho=0.85`, `k=3`):**
  - `d=64`: **`118`**
  - `d=128`: **`1,109`**
  - `d=384`: **`4,550,044`**
  - Ratio `N_crit(384) / N_crit(128)` = **`4,102.83×`** — exact match to the reviewer's 85-digit decimal calculation.
- **`#8` Heterogeneous multi-topic interference via truncated PGF convolution:** `MAE = 0.00005`, `max_abs_err = 0.00014` across all four multi-cluster mixtures (`s=0.72` sat near saturation `0.9999–1.0000`; mid-survival stress regime remains a natural follow-up).
- **`#9` Correlated departure (`alpha in {0.00..0.75}`, `s=0.72`, `rho=0.85`, `N=20k`):** saturated at `1.0000` across all `alpha`; a lower-`s` regime (`s ~ 0.50`) is needed to expose non-trivial correlation gaps.

## Phase 3 — Computational Economics (`#10`–`#11`; `research_round184_phase3.py`)
Larger memory budgets (`16, 32, 64, 128 MiB`) × slice admission thresholds `M in {2, 3, 4, 6}` on held-out Zipfian workload (`density=0.25`, **`5,120/5,120` verified outputs, `0` mismatches**):

| Budget | `avx512` | `persistent` | `M=2` | `M=3` | `M=4` | **`M=6`** |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `16 MiB` | `283.63` | `633.03` | `398.09` | `257.52` | `176.78` | **`150.24`** |
| `32 MiB` | `275.56` | `617.73` | `436.96` | `281.18` | `197.99` | **`169.68`** |
| `64 MiB` | `287.53` | `537.83` | `510.64` | `478.97` | `407.74` | **`209.95`** |
| `128 MiB` | `405.70` | `464.37` | `410.83` | `383.67` | `375.16` | **`371.08`** |
| **Grand Total** | `1,252.42` | `2,252.96` | `1,756.51` | `1,401.33` | `1,157.67` | **`900.95`** |

**`M=6` wins at every single budget** (`28.1%` faster than `avx512`, `60.0%` faster than `persistent`).

## Phase 2 Follow-Up — Mid-Survival PGF & Correlated Departure (`research_round184_part4.py`)
- **`#8` Heterogeneous multi-topic truncated PGF convolution (`400` GPU trials/mixture, right in `[0.38, 0.80]`):** **`MAE = 0.01240`**, `max_abs_err = 0.03635`:
  - `two_cluster_mid` (`s=0.585`): `pred=0.7661`, `emp=0.8025` (`err=0.0364`)
  - `three_cluster_mid` (`s=0.605`): **`pred=0.7331`, `emp=0.7375` (`err=0.0044`)**
  - `near_dup_pressure` (`s=0.595`): **`pred=0.3851`, `emp=0.3875` (`err=0.0024`)**
  - `tight_spike_mix` (`s=0.625`): **`pred=0.6861`, `emp=0.6925` (`err=0.0064`)**
- **`#9` Correlated/clustered departure (`s=0.50`, `rho=0.87`, `N=15k`, `k=3`, `400` trials, `iid_pred=0.0000`):**
  - `alpha=0.00`: `0.0000` (`gap=0.0000`)
  - `alpha=0.25`: `0.0425` (`gap=+0.0425`)
  - `alpha=0.50`: `0.4475` (`gap=+0.4475`)
  - `alpha=0.75`: `0.7875` (`gap=+0.7875`)
  - `alpha=0.90`: `0.9500` (`gap=+0.9500`)
  - Clustering reduces effective independent competitor count `N_eff`, making the i.i.d. Beta/PGF law a strictly conservative lower bound on survival.

## Phase 2 Follow-Up — `#6` Cross-Domain 2×2 Interaction (`research_round184_part5.py`)
`5` fresh partition seeds each on BEIR **NFCorpus** and full BEIR **FiQA-57k** (frozen margin rule `t_lo=-0.10, t_hi=+0.02`):
- **NFCorpus:** `B - A = +0.000962` (**`5/5` > 0**), `D - C = -0.000262` (**`C > D: 5/5`**), `D - E = +0.002387`
- **FiQA-57k:** `B - A = +0.001613` (**`5/5` > 0**), `D - C = -0.001043` (**`C > D: 4/5`**), `D - E = +0.002704`
- Combined with SciFact (`20/20` `B > A`), the active-first presentation-order artifact replicates on **`30/30` seeds across all three domains**, while fixed `7+3` score-merged wins `5/5` (NFCorpus) and `4/5` (FiQA-57k).

## Phase 2 Follow-Up — `#5` Untouched 4th Corpus Confirmation (`research_round184_part6.py`, TREC-COVID)
Full **171,332-document** BEIR `trec-covid` corpus (`n_queries=50`, `5` fresh partition seeds at `frac_active=0.65`):
- `p=0`: `lost=1.40/45.80` (`3.06%`), `ub95=0.1117`, `dor=0.7760`, `nDCG@10=0.4538`
- `p=5`: `lost=1.40/45.80` (`3.06%`), `ub95=0.1117`, `dor=0.7760`, **`nDCG@10=0.4545`** (matches/edges `global_top10`)
- `p=7`: `lost=1.20/45.80` (`2.62%`), `ub95=0.1043`, `dor=0.7400`, `nDCG@10=0.4510`
- **`p=8`**: `lost=0.80/45.80` (**`1.75%`**), `ub95=0.0911`, **`dor=0.6960`**, `nDCG@10=0.4516`
- `p=9`: `lost=0.20/45.80` (**`0.44%`**), `ub95=0.0705`, `dor=0.5880`, `nDCG@10=0.4464`
- `p=10`: `lost=0.00/45.80`, `ub95=0.0633`, `dor=0.0000`, `nDCG@10=0.4261`
- **Statistical-power note:** because `trec-covid` only has `50` test queries, even `0/45.8` losses yields `ub95 = 0.0633 > 0.05`; a larger untouched query set (`>= 500` baseline-hit queries) is still required for formal `<5%` upper-bound adoption.

## Artifact Checksums
- `runs_v3/research_round184_phase1/results.json`: `b4b6588a31212ecbc0010003cf5798075f5951aa76c8a14bf05462b85ea690b6`
- `runs_v3/research_round184_phase2/results.json`: `416e627f3e26cbdf98bb4b065993ac4a432ca62e77434a5a72195b44652d9424`
- `runs_v3/research_round184_phase3/results.json`: `f00e6986444ff8405de87b85db119a07e1f6f8a353a33556662a66dba8f97a25`
- `runs_v3/research_round184_part4/results.json`: `972fb498a6eb18d28752305391aa5660d5065fa9a125b71718795178650103a8`
- `runs_v3/research_round184_part5/results.json`: `138de966c6a1b704f6fd42e6d3168e7db7bef0338a46157f45c6678ece2387c6`
- `runs_v3/research_round184_part6/results.json`: `cf79df8db191b844c9305a2398da36ae6b993517492148d5324f1fab42c639b3`

## Status
All critical Phase 1 fixes (`#1`–`#3`, `#12`), exact crossings (`#7`), PGF formulation (`#8`), and larger-budget admission sweep (`#10`–`#11`) are complete and manifest-verified. Keep autonomous permanent writes and shared production serving in shadow mode pending independent review of Round 184.
