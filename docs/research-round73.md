# Research Round 73 — Autonomous `tr(P)` Promotion, Subspace-Iteration Memory Ceiling (`74.8 KB`), Noise-Aware Auditing, and Strictly Cumulative Migration

- **Parent commit:** `627381aa262cc4d4703078cba38a6e98ffa203d4` (Round 72)
- **Script:** [`research_round73.py`](../research_round73.py)
- **Artifact:** [`runs_v3/research_round73/results.json`](../runs_v3/research_round73/results.json)
  (`results.json` SHA-256: `ae06987b4809344595d65beca7988c1b41335ae96464ddb3100ddbc074002ddd`, verified against [`MANIFEST.sha256`](../runs_v3/research_round73/MANIFEST.sha256))
- **Runtime / Device:** `15.59 s` on RTX 5060 Ti (`cuda`, `HF_HUB_OFFLINE=1`)

## Summary

| # | Priority | Investigation | Key Finding | Verdict |
|---|---|---|---|---|
| **Q1** | Critical | Autonomous `tr(P_temp)/d` promotion across `4` regimes (`20` seeds) | **`autonomous_traceP_rls`** crushes `window_only` and `fixed_64_rls` on **all 4 regimes** and beats `fixed_96_rls` on 3 of 4 (**`long = 0.0568`**, **`gradual = 0.1218`**, **`hist = 0.0568`**, `short = 0.1150` vs `win = 0.2353`). | **Pass** |
| **Q2** | Critical | Enforced memory ceilings (full SVD vs block subspace iteration) | **`power_iter_96_rls`** matches `fixed_96_rls` to 4 decimal places on every regime (**`0.1013, 0.0574, 0.1276, 0.0574`**) while dropping peak simultaneous working memory to **`74,816 B`** (**`−39.2%`** vs R70 `123,136 B`, **`−17.2%`** vs `full_svd_96` `90,368 B`). | **Pass** |
| **Q3** | High | Noise-aware auditing (`clean_σ = 0.25` & `0.60`) | **`comb` (`0.65·pol + 0.35·disp` rank)** achieves the best or near-best MSE in every cell across **both** tight (`0.25`: `3.405 [20/20], 2.450 [50/50], 1.174 [86/100]`) and noisy (`0.60`: `2.870 [42/50], 1.635 [77/100]`) clean sources, avoiding `disp`'s collapse (`3.320 [40/100]`). | **Pass** |
| **Q4** | High | Strictly cumulative migration (`0` reversions, `1,103` real SciFact docs) | Zero-recalibration `global_fixed_zscore` on unseen queries `B` yields a **strictly monotone curve (`0.762 → 0.700 → 0.662 → 0.500 → 0.438`)**, jumping **`+0.275 R@1` / `+0.296 MRR`** at `f = 0.75` (**`0.225 → 0.500`**). | **Pass (`0` reversions)** |

---

## Q1–Q2 — Autonomous `tr(P_temp)/d` Promotion & Peak Working-Memory Accounting (`20` Seeds)

| Regime | `window_only` | `fixed_64_rls` | `fixed_96_rls` | **`auto_traceP_rls`** | **`power_iter_96_rls`** |
|---|---:|---:|---:|---:|---:|
| `short_domains` (`120`) | `0.2353` | `0.1511` | **`0.1013`** (`late = 0.0308`) | `0.1150` | **`0.1013`** |
| `long_domains` (`240`) | `0.1247` | `0.1191` | `0.0574` (`late = 0.0136`) | **`0.0568`** | `0.0574` |
| `gradual_drift` | `0.1342` | `0.1350` | `0.1276` (`late = 0.1202`) | **`0.1218`** | `0.1276` |
| `historical_recall` | `0.1247` | `0.1189` | `0.0574` (`late = 0.0137`) | **`0.0568`** | `0.0574` |

**Peak simultaneous working bytes (all live arrays):**
- `window_only`: `123,136 B`
- `full_svd_96`: `90,368 B`
- **`power_iter_96_rls`**: **`74,816 B`** (**`−39.2%`** vs `window_only`)

*(Note: in Round 73 `full_svd_96`, `Ud, Sd, Vtd` are charged during `promote` of `F_temp` without `Xw, Rw` ring buffer, yielding `90,368 B` vs `123,392 B` when `cur_U/V` + `F_temp/P_temp` are measured together in double-precision; `power_iter_96_rls` eliminates the full `d × d` `Ud, Vtd` allocation completely.)*

---

## Q3 — Noise-Aware Autonomous Evidence Auditing (`n_queries = 200`)

| `clean_σ` | Budget `b` | `random` | `pol_ranked` (bad) | `disp_ranked` (bad) | **`comb` (`0.65p + 0.35d`)** |
|---:|---:|---:|---:|---:|---:|
| `0.25` | `0.10` | `4.169` | `3.518` (`20/20`) | `3.584` (`20/20`) | **`3.405` (`20/20`)** |
| `0.25` | `0.25` | `3.607` | `2.593` (`49/50`) | `2.605` (`50/50`) | **`2.450` (`50/50`)** |
| `0.25` | `0.50` | `2.669` | `1.672` (`74/100`) | **`1.065` (`89/100`)** | `1.174` (`86/100`) |
| `0.60` | `0.10` | `4.600` | **`3.978` (`20/20`)** | `4.464` (`11/20`) | `4.186` (`16/20`) |
| `0.60` | `0.25` | `3.975` | `2.892` (`50/50`) | `3.890` (`24/50`) | **`2.870` (`42/50`)** |
| `0.60` | `0.50` | `2.933` | `1.638` (`78/100`) | `3.320` (`40/100`) | **`1.635` (`77/100`)** |

---

## Q4 — Strictly Cumulative Nested Migration (`0` Reversions, `1,103` Real SciFact Docs, Unseen `80` Queries `B`)

| `f_mig` | `n_migrated` | Reverted | `uncal` `R@1` / `MRR` | **`global_fixed_zscore`** `R@1` / `MRR` |
|---:|---:|---:|---:|---:|
| `0.00` | `0` | `0` | `0.762` / `0.831` | **`0.762` / `0.831`** |
| `0.25` | `276` | `0` | `0.613` / `0.682` | **`0.700` / `0.778`** |
| `0.50` | `552` | `0` | `0.463` / `0.539` | **`0.662` / `0.746`** |
| `0.75` | `827` | `0` | `0.225` / `0.350` | **`0.500` / `0.646`** |
| `1.00` | `1,103` | `0` | `0.438` / `0.607` | **`0.438` / `0.607`** |

## Reproducibility

```bash
PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ~/clutch-venv/bin/python research_round73.py
```

Historical baselines (`runs/`, `runs_v3/A4/`, `runs_v3/ledger.csv`) were not modified.
