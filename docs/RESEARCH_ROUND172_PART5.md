# Research Round 172 Part 5 — Real BEIR FiQA Human-Query Semantic Memory Restoration (`#8`)

**Review commit addressed:** `8a2a066` (High item #8 — independently written queries, real hard negatives, pre-merge active-only baseline, exact unrounded penalty)
**Base commit:** `b27774ca3833285697df8da6177e2ce1b2d536ac`
**Corpus / Queries:** `100,000` real FiQA+TREC-COVID docs (`70%` active / `30%` dormant), `1,000` real human-written BEIR FiQA queries + ground-truth `qrels` (`Q[:500]` calibration, `Q[500:1000]` held-out).

## Results — `research_round172_part5.py` (`runs_v3/research_round172_part5/results.json`)
- **Calibration (`164` base-correct active queries, `alpha=0.01`):** exact unrounded `c* = 0.170029` (`1/164` calibration loss).
- **Held-out (`137` base-correct active queries):**

| Method | Penalty `c` | Active Losses | Loss Rate | 1-Sided 95% UB | Dormant Hit@1 | Dormant Hit@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `zero_penalty_c_0` | `0.000000` | `26/137` | `18.98%` | `25.34%` | `22.93%` | `50.38%` |
| **`calibrated_min_feasible`** | **`0.170029`** | **`0/137`** | **`0.00%`** | **`2.16%`** | `1.50%` | `9.40%` |

This replaces synthetic-noise saturation with a genuine semantic tradeoff: eliminating active interference drops dormant `Hit@10` from `50.38%` to `9.40%`, and the `n=137` held-out sample gives an honest one-sided 95% upper bound of `2.16%` (`< 299` queries needed to certify `< 1%` at 0 losses).
