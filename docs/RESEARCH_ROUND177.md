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

## Open Items
- Round 177 `#7` (same-process `ru_maxrss` vs cgroup accounting reconciliation) and `#8` (out-of-sample adaptive routing evaluation) remain open for follow-up.
- Keep autonomous permanent writes and shared production serving in shadow mode pending independent review of Round 177.
