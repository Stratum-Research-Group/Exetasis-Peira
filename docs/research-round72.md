# Research Round 72 — Serving-Only vs Zero-Window RLS, Exact End-to-End Working Memory, Fixed-Budget Dispersion Auditing, and Unseen-Shard Migration

- **Parent commit:** `63057030290967c63f550002ac11e572d8e899f8` (Round 71)
- **Script:** [`research_round72.py`](../research_round72.py)
- **Artifact:** [`runs_v3/research_round72/results.json`](../runs_v3/research_round72/results.json)
  (`results.json` SHA-256: `381810a39f2f4d7c02520b130d24cc54367e5e67bedd4a532a8a3dc138d5eb7e`, verified against [`MANIFEST.sha256`](../runs_v3/research_round72/MANIFEST.sha256))
- **Runtime / Device:** `11.12 s` on RTX 5060 Ti (`cuda`, `HF_HUB_OFFLINE=1`)

## Summary

| # | Priority | Investigation | Key Finding | Verdict |
|---|---|---|---|---|
| **Q1–Q2** | Critical | Promotion vs serving-only & **exact end-to-end working bytes** (`20` seeds) | **`r72_serving_only`** eliminates R71's steady-state bias (**`late = 0.0138 / 0.0140`**, exact R70 parity) while cutting switch error (`0.357 → 0.247`). **`r72_zero_window_rls_promote`** cuts exact peak from **`155,904 B → 90,368 B` (`−42.0%` vs R71, `−26.6%` vs R70)** and hits best `sw = 0.173` on `shuffled_144`, trading higher `late = 0.095`. | **Pass** |
| **Q3** | High | Fixed-budget independent auditing (`b ∈ {0.10, 0.25, 0.50}`) | **`disp_ranked`** catches **`20/20` (`b=0.10`)**, **`50/50` (`b=0.25`)**, and **`89/100` (`b=0.50`)** supermajority misinformation queries (`mse: 4.674 → 1.064`, **`2.55× ↓`** vs random `2.717`). | **Pass** |
| **Q4** | High | Nested out-of-shard migration (`fit` on `A`, test **unseen `B`**, `1,000+` docs) | Zero-recalibration `global_fixed_zscore` transfers cleanly to unseen queries `B`: **`f=0.75`: `R@1: 0.263 → 0.525` (`+0.262`), `MRR: 0.379 → 0.665` (`+0.286`)**. | **Pass** |

---

## Q1–Q2 — Promotion vs Serving-Only & Exact End-to-End `.nbytes` (`20` Seeds)

| Schedule | Mode | `all_err` | `switch_err` | `late_err` | Exact Peak Bytes |
|---|---|---:|---:|---:|---:|
| `original_240` | `r70_window_only` | `0.1238` | `0.3570` | `0.0138` | `123,136 B` |
| `original_240` | `r71_promote_window` | `0.0951` | `0.2468` | `0.0164` | `155,904 B` |
| `original_240` | **`r72_serving_only`** | **`0.0935`** | `0.2468` | **`0.0138`** | `155,904 B` |
| `original_240` | **`r72_zero_window_rls_promote`** | `0.1210` | **`0.2085`** | `0.0945` | **`90,368 B`** |
| `shuffled_144` | `r70_window_only` | `0.1984` | `0.3252` | `0.0140` | `123,136 B` |
| `shuffled_144` | `r71_promote_window` | `0.1478` | `0.2210` | `0.0236` | `155,904 B` |
| `shuffled_144` | **`r72_serving_only`** | `0.1442` | `0.2213` | **`0.0140`** | `155,904 B` |
| `shuffled_144` | **`r72_zero_window_rls_promote`** | **`0.1334`** | **`0.1730`** | `0.0955` | **`90,368 B`** |

---

## Q3 — Fixed-Budget Independent Auditing (`n_queries = 200`, `50%` Bad `12–14`-Echo)

| Budget `b` | `no_audit` | `random_audit` | `pol_ranked` (bad caught) | **`disp_ranked`** (bad caught) |
|---:|---:|---:|---:|---:|
| `0.10` (`20`) | `4.674` | `4.282` | **`3.737`** (`20/20`) | `3.811` (`20/20`) |
| `0.25` (`50`) | `4.674` | `3.695` | `2.612` (`48/50`) | **`2.561` (`50/50`)** |
| `0.50` (`100`) | `4.674` | `2.717` | `1.389` (`78/100`) | **`1.064` (`89/100`)** |

---

## Q4 — Nested Out-of-Shard Migration (`MiniLM ↔ BGE-small`, Unseen `80` Queries `B`)

`Q_hat` and `(μ_n, σ_n, μ_m, σ_m)` fitted strictly on disjoint non-gold shard `A` pool docs (`512` docs); evaluated cold on unseen query shard `B` across `1,000+` real SciFact abstracts.

| `f_mig` | `uncal` `R@1` / `MRR` | **`global_fixed_zscore`** `R@1` / `MRR` |
|---:|---:|---:|
| `0.00` | `0.762` / `0.831` | `0.762` / `0.831` |
| `0.25` | `0.637` / `0.708` | **`0.688` / `0.778`** |
| `0.50` | `0.525` / `0.606` | **`0.600` / `0.725`** |
| `0.75` | `0.263` / `0.379` | **`0.525` / `0.665`** |
| `1.00` | `0.438` / `0.607` | `0.438` / `0.607` |

## Reproducibility

```bash
PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ~/clutch-venv/bin/python research_round72.py
```

Historical baselines (`runs/`, `runs_v3/A4/`, `runs_v3/ledger.csv`) were not modified.
