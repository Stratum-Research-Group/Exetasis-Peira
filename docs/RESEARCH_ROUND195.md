# Research Round 195 — Review `68ba461` Response

- **Review baseline:** `68ba461` (`Round 194 independently reviewed`)
- **Code baseline commit:** `371945adedfab1642648929aa8f58d553ad264a5`
- **Artifacts:** `runs_v3/research_round195/results.json` (`sha256=851a40173edd1b93e7130a6735f3146f873b68935ce64064ce3992898a83f01e`), verified via `MANIFEST.sha256`
- **Scripts:** `round195_worker.py`, `research_round195.py`
- **Unit tests:** `60/60 OK`
- **Deployment status:** Autonomous permanent writes and shared production serving remain in **shadow mode**.

## Summary of All 7 Round 195 Directions

| # | Priority (`68ba461`) | Status | Key Verified Evidence |
|---|---|---|---|
| 1 | Complete live refusal validation | **Resolved** | `validate_refusal_v195` requires ALL channels empty (`act`, `dor`, `comb`, `revs`), normalized `gen==ar==mv==-1`, and strict allowed reason; rejects malformed non-empty `act`/`dor` even when `comb` is empty. |
| 2 | Bind request IDs to completed outcomes | **Resolved** | `evaluate_outcomes_v195` recomputes ALL counters from `(req_id, outcome)` records; rejects duplicate IDs, missing IDs, invalid tags, and all-refused runs. |
| 3 | Exact publication intervals during concurrency | **Verified** | **`63,990` served** + **`10` normalized empty transient refusals** = exact **`64,000`** bound outcomes across live `mv=1→2`, `doc 2` revocation, and `gen=1→2` (`gen2=63,649`, **`iv_viol=0`**, **`err=0`**, **`disc=0`**). |
| 4 | Integrated inode + exact span accounting | **Resolved** | Integrated into `AuthBoundCompactCacheV195`. All 5 Windows controls exact: 3 overlapping → **`1,024 B`**, 4th disjoint → **`1,536 B`**, 2 disjoint slices → **`256 B`**, mixed ndarray alias → **`512 B`**, partial raw mapping → **`4,096 B`**. |
| 5 | Numerical ranking boundaries | **Verified** | Query-preserving orthogonal reflection (`4,096` vectors): **`fp64_max_diff=1.11e-16`**, **`fp32_max_diff=4.47e-08`**, `top10_exact_match=True`. |
| 6 | Simultaneous 20-comparison Bonferroni | **Verified** | Exact match to review `68ba461`: `p=8` → `0.01321` (fails `<1%`), **`p=9`** → **`0.00967`** (**passes `<1%` simultaneously across all 20 comparisons**). |
| 7 | Isolated Y-cache memoization performance | **Verified** | 3-arm decomposition (`warm_both` / `y_only` via `_channel_slice_cache.clear()` / `cold_none`): `57,638` docs → **`4.335 ms`** / **`26.71 ms`** / **`245.34 ms`** (**`9.19×`** Y-memo × **`6.16×`** slice = **`56.6×`**); `100,000` docs → **`7.842 ms`** / **`48.542 ms`** / **`622.35 ms`** (**`12.82×`** Y-memo × **`6.19×`** slice = **`79.4×`**). |

## Part 2 — `#6` 7th Untouched BEIR Dataset: SciDocs (`25,657` docs, `1,000` queries, `0` overlap)

- **Artifact:** `runs_v3/research_round195_part2/results.json` (`sha256=aab085a35fbe239f2a18450aecebfa51a8d3010b5bdc124dab5c0a9d84dc94e2`), verified via `MANIFEST.sha256`
- **Script:** `research_round195_part2.py` (`enc=49.96s`, `frac=0.35`, `5` seeds `301..305`, `overlap=0` against all 6 prior BEIR datasets)

| Policy | Mean `nDCG@10` | Active Hit@10 | Dormant Hit@10 | Max `ub95` | Max `bonf20` | `<5%` seeds |
|---|---:|---:|---:|---:|---:|---:|
| `active_only_10_0` | 0.1762 | 0.5745 | 0.0000 | 0.0000 | 0.0000 | 5/5 |
| `global_p0` | 0.2164 | 0.4972 | 0.3784 | 0.1718 | 0.1907 | 0/5 |
| `p7_merged` | 0.2161 | 0.5249 | 0.3401 | 0.1153 | 0.1316 | 0/5 |
| `p8_merged` | 0.2127 | 0.5418 | 0.2933 | 0.0911 | 0.1060 | 0/5 |
| `p9_merged` | 0.2027 | 0.5581 | 0.2022 | **0.0461** | 0.0576 | **5/5** |

`p=9` is the only tested policy that clears `<5%` active-loss (`5/5` seeds) on untouched SciDocs while delivering `+0.0265` nDCG@10 (`+15.0%` relative) over active-only. Under the stricter 20-comparison Bonferroni adjustment (`0.0576`), SciDocs transparently demonstrates that `<=1%` universal loss cannot be assumed across low-signal scientific tasks.

