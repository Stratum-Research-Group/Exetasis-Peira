# Research Round 71 — Provisional RLS + Autonomous Rank Learning, Targeted Auditing, 100/100 Rolling Migration Wins, and Working-Memory Limits

- **Parent commit:** `41af56d391c204bf1459367783999be1076a6ce5` (Round 70)
- **Script:** [`research_round71.py`](../research_round71.py)
- **Artifact:** [`runs_v3/research_round71/results.json`](../runs_v3/research_round71/results.json)
  (`results.json` SHA-256: `61444ef002efcc1a46c4df2057a71197a3034d6fd74f48c29f829ba38083e0e7`, verified against [`MANIFEST.sha256`](../runs_v3/research_round71/MANIFEST.sha256))
- **Runtime / Device:** `7.57 s` on RTX 5060 Ti (`cuda`, `HF_HUB_OFFLINE=1`)

## Summary

| # | Priority | Investigation | Key Finding | Verdict |
|---|---|---|---|---|
| **Q1** | Critical | Immediate provisional RLS + autonomous rank learner (`20` seeds) | Slashes transition error **`−26.1%`** (**`0.2790 → 0.2061`**, `d = −0.0729`, 95% CI `[−0.0746, −0.0712]`, **`20/20` wins**) and overall error (`0.1243 → 0.0953`, **`20/20`**) with **`100%` rank agreement**, `20,099 B` permanent bytes, and `peak = 57,344 B` (**`2.15×` smaller** than R70's dense-window SVD `123,136 B`!). | **Pass (headline result)** |
| **Q2** | Critical | Targeted independent evidence auditing | Resolves even **`14:2` supermajority echoes** at `σ = 0.08` (**`10.392 → 0.652`, `15.9× ↓`**) and `12:4` (**`7.271 → 0.492`, `14.8× ↓`**). Honest limit: at `σ = 0.60`, the polarization trigger fires only `11–32%` of the time. | **Pass (trigger limit noted)** |
| **Q3** | High | Rolling migration (`20` repeats × `5` mixed `f_mig`, real SciFact) | `global_fixed_zscore` wins **`20/20` repeats at every single mixed fraction (`100/100` wins overall!)**, e.g. `f=0.50`: **`0.472 → 0.630`**, `f=0.75`: **`0.342 → 0.539`**, `f=0.90`: **`0.321 → 0.519`**. | **Pass (`100/100` wins)** |
| **Q4** | High | Adaptive rank learning under working-memory limits | Dense-window SVD refit peaks at `116,992–123,136 B` (`cap_r = 4..16`), vs Q1's streaming provisional RLS peaking at **`57,344 B` (`2.15×` smaller working memory!)**. | **Pass** |

---

## Q1 — Provisional RLS + Autonomous Low-Rank Learner (`d = 64, T = 1,200, 20 seeds`)

| Method | Overall Err | First-100 Transition Err | Final-140 Steady Err | Steady Rank Agree | Perm Bytes | Peak Working Bytes |
|---|---:|---:|---:|---:|---:|---:|
| `R70 rank_only` | `0.1243` | `0.2790` | **`0.0139`** | **`1.00`** | `20,099 B` | `123,136 B` (from Q4) |
| **`R71 prov_RLS`** | **`0.0953`** | **`0.2061`** | `0.0161` | **`1.00`** | `20,099 B` | **`57,344 B`** (`active = 34%`) |

Paired deltas (`R71 − R70`, `20` seeds):
- Overall: **`−0.0291`** (`20/20` wins)
- First-100 transition: **`−0.0729`**, 95% CI `[−0.0746, −0.0712]` (**`20/20` wins**)
- Final-140 steady state: `+0.0022` (established knowledge preserved)

---

## Q2 — Independent Evidence Auditing (`K = 16, bias = 0.65`)

| `n_echo` | `σ_echo` | `naive_equal` | `gated_no_audit` | **`audit_1_on_flag`** | Audit Rate |
|---:|---:|---:|---:|---:|---:|
| `4` | `0.08` | `0.952` | `3.373` | **`0.394`** | `1.00` |
| `4` | `0.60` | `1.168` | `4.384` | **`0.432`** | `0.92` |
| `12` | `0.08` | `7.271` | `3.382` | **`0.492`** | `1.00` |
| `12` | `0.60` | `7.849` | `6.645` | `5.010` | `0.32` |
| `14` | `0.08` | `10.392` | `3.760` | **`0.652`** | `1.00` |
| `14` | `0.60` | `11.075` | `10.295` | `9.603` | `0.11` |

---

## Q3 — Repeated Rolling Migration (`20` Draws per `f_mig`, Real SciFact `MiniLM ↔ BGE-small`)

| `f_mig` | `uncal` `R@1` (`± std`) / `MRR` | **`global_fixed_zscore`** `R@1` (`± std`) / `MRR` | `MRR` Wins |
|---:|---:|---:|---:|
| `0.00` | `0.750 ± 0.000` / `0.816` | `0.750 ± 0.000` / `0.816` | `0/20` (tie) |
| `0.10` | `0.688 ± 0.027` / `0.755` | **`0.724 ± 0.021` / `0.792`** | **`20/20`** |
| `0.25` | `0.583 ± 0.049` / `0.659` | **`0.676 ± 0.031` / `0.758`** | **`20/20`** |
| `0.50` | `0.472 ± 0.056` / `0.551` | **`0.630 ± 0.038` / `0.716`** | **`20/20`** |
| `0.75` | `0.342 ± 0.054` / `0.445` | **`0.539 ± 0.027` / `0.649`** | **`20/20`** |
| `0.90` | `0.321 ± 0.032` / `0.437` | **`0.519 ± 0.017` / `0.627`** | **`20/20`** |
| `1.00` | `0.488 ± 0.000` / `0.603` | `0.488 ± 0.000` / `0.603` | `0/20` (tie) |

---

## Q4 — Working-Memory Rank Cap (`d = 64`, Dense-Window SVD)

| Rank Cap | `mean_err` | Mean Perm Bytes | Max Perm Bytes | Peak Working Bytes (incl. refit) |
|---:|---:|---:|---:|---:|
| `cap_r = 4` | `0.1655` | `18,083 B` | `18,432 B` | `116,992 B` |
| `cap_r = 8` | `0.1454` | `19,023 B` | `20,480 B` | `119,040 B` |
| `cap_r = 16` | `0.1255` | `20,087 B` | `24,576 B` | `123,136 B` |

## Reproducibility

```bash
PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ~/clutch-venv/bin/python research_round71.py
```

Historical baselines (`runs/`, `runs_v3/A4/`, `runs_v3/ledger.csv`) were not modified.
