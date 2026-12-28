# Research Round 183 — Genuine Byte Accounting, Committed-`Y` Score Merging, Analytical Interference Law, and Unconfounded Causal Routing

**Review baseline:** `1edf75e`  
**Parent repo commit:** `3fe3522821b363e75445f81460bd3ca33d55881e`  
**Worker:** `round183_worker.py` (`AuthBoundCompactCacheV183`, `evaluate_migration_metrics_v183`)

## Phase 1 — Critical Engineering (`#1`–`#5`, `research_round183_phase1.py`)
- **`#1` Provenance:** exact `round183_worker.py` SHA-256 recorded in `results.json` and manifest.
- **`#2` Genuine physical memory accounting (`max_bytes=1`):** inspected actual `ImmutableCacheEntryV173` NumPy arrays (`X_comp` + `elig_ids`) and channel slices: **`x_comp_bytes=0`, `elig_ids_bytes=0`, `slice_bytes=0`, `total_bytes=0`** (previously `384 B` leaked). `served_comb_size=10`, `ok=True`.
- **`#3` Immutable snapshot score merging (committed `Y` matrix, never `X_mig`):** exact reviewer test (doc `2` updated to `0.35`, others `0.0`): **`top3=[2, 0, 1]`, `revs=[1, 0, 0]`, `scores=[0.35, 0.0, 0.0]`**, `ok=True`.
- **`#4` Refused-response revision validation:** rejected refused response carrying `got_revs=[99]` (`nonempty_refusal_errors=1`) and refused response carrying non-sentinel `got_gen=1` (`nonempty_refusal_errors=1`). `ok=True`.
- **`#5` Forced barrier-synchronized concurrent migration schedules:** `20` schedules × `100` reads (`2,000` reads) with forced revocation of winning doc `2` at schedule `5` and concurrent membership migrations: **`disclosures=0`, `ordering_errors=0`**, `ok=True`.

## Phase 2 — Mathematical & Retrieval Research (`#6`–`#9`, `research_round183_phase2.py`)
- **`#6` Exact equivalence (`global_top10` vs `p=0`):** `0` mismatches on NFCorpus (`3,237/3,237`) and `0` mismatches on SciFact (`1,109/1,109`).
- **`#7` Bonferroni joint 95% bounds (one-sided 97.5% per dataset) for `p=7`:**
  - NFCorpus: `86/2,063`, `ind_ub95=0.049668`, **`joint_bonferroni_ub975=0.051229`** (`joint_le_5pct=False`)
  - SciFact: `15/581`, `ind_ub95=0.039477`, **`joint_bonferroni_ub975=0.042225`** (`joint_le_5pct=True`)
  - Matches the reviewer's independent binomial inversion calculation to all four decimal places.
- **`#8` Twenty-seed allocation × presentation replication (SciFact):**
  - `B - A` (active-first): **`+0.007236`** (**`20/20` seeds positive**)
  - `D - C` (score-merged): **`+0.000263`** (`7/20` negative — negligible once score-merged)
  - `D - E` (vs matched random): `+0.006597`
- **`#9` Analytical geometric interference prediction vs materialized GPU (`n_q=120` real SciFact queries, exact Beta spherical coordinate law `(Z+1)/2 ~ Beta((d-2)/2, (d-2)/2)`):**
  - **`MAE = 0.01006`** (**`1.0%` MAE across all 15 `(rho, N)` cells**!), **`max_abs_error = 0.03208`**!

| `rho` | `N` | Analytical | Empirical GPU | Abs Error |
| ---: | ---: | ---: | ---: | ---: |
| 0.50 | 10,000 | 0.9504 | 0.9417 | 0.0087 |
| 0.50 | 50,000 | 0.9323 | 0.9333 | **0.0010** |
| 0.50 | 100,000 | 0.9184 | 0.9167 | 0.0017 |
| 0.70 | 10,000 | 0.8396 | 0.8250 | 0.0146 |
| 0.70 | 50,000 | 0.7580 | 0.7667 | 0.0087 |
| 0.70 | 100,000 | 0.7411 | 0.7333 | 0.0077 |
| 0.85 | 10,000 | 0.6568 | 0.6583 | **0.0015** |
| 0.85 | 50,000 | 0.5489 | 0.5583 | 0.0094 |
| 0.85 | 100,000 | 0.5033 | 0.4917 | 0.0116 |
| 0.90 | 10,000 | 0.4428 | 0.4667 | 0.0239 |
| 0.90 | 50,000 | 0.3334 | 0.3250 | 0.0084 |
| 0.90 | 100,000 | 0.3008 | 0.3083 | 0.0075 |
| 0.95 | 10,000 | 0.1654 | 0.1333 | 0.0321 |
| 0.95 | 50,000 | 0.0868 | 0.0750 | 0.0118 |
| 0.95 | 100,000 | 0.0643 | 0.0667 | **0.0023** |

## Phase 3 — Unconfounded Executable Causal Routing (`#11`–`#12`, `research_round183_phase3.py`)
4 truly independent arms in randomized order; `causal_router` owns its **own initially empty 32 MiB LRU cache** and pays for every rebuild it triggers. Dynamic alternating permission regimes (`L_auth: 1 -> 15 -> 2 -> 20`). **`3,200/3,200` verified outputs, `0` mismatches**:

| Density | Rebuilt FP32 Regret | Persistent FP32 Regret (reb/hit) | AVX-512 INT8 Regret | **Causal Router Regret (reb/hit)** |
| ---: | ---: | ---: | ---: | ---: |
| 10% | `161.8 ms` | `46.6 ms` (`67/133`) | `75.8 ms` | **`34.5 ms`** (`27/106`) |
| 25% | `455.5 ms` | `131.2 ms` (`67/133`) | `146.6 ms` | **`75.0 ms`** (`27/106`) |

## Phase 2 Follow-Up — `#10` Local vs Shared-Corpus Interference (`research_round183_part4.py`)
`n_q=120` real SciFact queries, `k=3`, comparing `N` local distractors around each target `x_i` vs ONE shared `N`-vector pool (`N // 120` distractors per centroid):
- `rho=0.70, N=120k`: `local=0.7417` vs `shared=0.8917` (**`+0.1500`**)
- `rho=0.85, N=120k`: `local=0.5000` vs `shared=0.7083` (**`+0.2083`**)
- `rho=0.90, N=120k`: `local=0.2833` vs `shared=0.5750` (**`+0.2917`**)
- `rho=0.95, N=120k`: `local=0.0750` vs `shared=0.2833` (**`+0.2083`**)

Across all 12 `(rho, N)` cells, shared-corpus survival exceeds local survival by **`+9.2 pp` to `+41.7 pp`**, establishing the analytical `#9` formula as a conservative worst-case safety floor for multi-topic memory capacity.

## Extensions (`research_round183_ext.py`, `research_round183_ext2.py`)
- **Cross-corpus validation of `#9` Beta spherical interference law (`n_q=100` each, `15` `(rho, N)` cells):**
  - **NFCorpus** (`mean_s=0.4069`): **`MAE=0.00938`**, `max_abs_error=0.02285`
  - **FiQA-57k** (`mean_s=0.5792`): **`MAE=0.00778`**, `max_abs_error=0.02240`
  - Together with SciFact (`MAE=0.01006`), the analytical law achieves **`<= 1.0%` MAE across all three domains**.
- **Unconfounded `#11` causal router under tight LRU budgets & Zipfian reuse (`7,680/7,680` verified outputs, `0` mismatches):**
  - `10%` (`8 MiB`): `avx512_int8` wins (`R_T=25.8 ms` vs `89.0 ms` causal / `114.9 ms` persistent)
  - `10%` (`16 MiB`): `avx512_int8` wins (`R_T=44.5 ms` vs `80.0 ms` causal / `136.9 ms` persistent)
  - `10%` (`32 MiB`): **`causal_router` wins** (`R_T=24.3 ms` vs `48.2 ms` persistent / `65.5 ms` AVX-512)
  - `25%` (`8 / 16 / 32 MiB`): `avx512_int8` wins at all three budgets (`0.3 / 0.2 / 47.0 ms` vs `329.3 / 314.4 / 257.8 ms` causal).
  - **Systems rule:** caching/causal routing wins when the LRU budget holds `>= 4` hot permission slices; below that, `avx512_int8` dominates.

- **Budget-aware causal router validation (`research_round183_ext3.py`, `7,680/7,680` verified outputs, `0` mismatches):**
  - Admission rule: enable FP32 caching only when `(seen >= 1) and (4 * est_slice_bytes <= budget)`; otherwise route directly to `avx512_int8`.
  - Grand total cumulative regret across all 6 `(density, budget)` regimes:
    - `persistent_fp32`: `1,567.28 ms`
    - `naive_causal`: `1,246.88 ms`
    - `avx512_int8`: `170.08 ms`
    - **`budget_aware_causal`**: **`123.47 ms`** (`92.1%` lower than `persistent_fp32`, `90.1%` lower than `naive_causal`, `27.4%` lower than `avx512_int8`).

- **Dimensionality scaling of `#9` Beta spherical interference law (`research_round183_ext4.py`, `s=0.65`, `rho=0.85`, `k=3`):**
  - `d=64`: `N_crit=1,000` (`P(100k)=0.0000`)
  - `d=128`: `N_crit=10,000` (`P(100k)=0.0000`, GPU spot-check `0.0` vs `0.0`)
  - `d=384`: `N_crit=10,000,000` (`P(100k)=0.9999`, `P(1M)=0.9680`, GPU spot-check `1.0` vs `1.0`)
  - `d=768`: `N_crit > 10,000,000` (`P(1M)=1.0000`, GPU spot-check `1.0` vs `1.0`)
  - `d=1536`: `N_crit > 10,000,000` (`P(1M)=1.0000`)
  - All three GPU spot-checks matched the analytical Beta law with **`abs_err = 0.0`**.

## Artifact Checksums
- `runs_v3/research_round183_phase1/results.json`: `2b5c511519161570714e347ace7489243623efa5cb5fab382ce719ba00dc6311`
- `runs_v3/research_round183_phase2/results.json`: `e8c25a237dabb12ab64371167f724f76b3189e60437156f28f96ccf07e856236`
- `runs_v3/research_round183_phase3/results.json`: `61d1d3f1c26b0430f8aac3ec7e5974ebf79bd7ecd0bf284b52c2c645dda9b277`
- `runs_v3/research_round183_part4/results.json`: `4eda21039f4721206cc481753ca11c72d2bb7023110f04ee124a8c6744995270`
- `runs_v3/research_round183_ext/results.json`: `cfd3968fff84e733eb32059cee1c2fd24d99123cff9f12314205925e628caa3f`
- `runs_v3/research_round183_ext2/results.json`: `17733697dbf3b63905cc4b7ce0a9711166d77bed29730197303472f490b20da3`
- `runs_v3/research_round183_ext3/results.json`: `e83ab6fd2547797745df08fb27984cffeb4b5ccf724bacf40c80cf1c77718061`
- `runs_v3/research_round183_ext4/results.json`: `a88c6f18cc8c444ce4df011cc6b6ac99d94f0ad1b6c5ac1ac3967556532bc45f`

## Status
All 12 Round 183 investigations (`#1`–`#12`) are complete and manifest-verified. Autonomous permanent writes and shared production serving remain in shadow mode pending independent review of Round 183.
