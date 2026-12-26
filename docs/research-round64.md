# Research Round 64 — Active Migration Coverage (Synthetic + Real SciFact), Equal-Peak Reversible Branching, Source-Cluster GLS, and Cold-Start Hybrid Calibration

- **Parent commit:** `d92bd4265c1b02b811d69d755fd909d81d1b9112` (Round 63)
- **Script:** [`research_round64.py`](../research_round64.py)
- **Artifact:** [`runs_v3/research_round64/results.json`](../runs_v3/research_round64/results.json)
  (`results.json` SHA-256: `60e1c25c12bab7ab4f3630287990032befc8b5cb958713b8c32ac0d4cd647fe9`, verified against [`MANIFEST.sha256`](../runs_v3/research_round64/MANIFEST.sha256))
- **Elapsed runtime:** `26.53 s` (includes local CPU encoding of `320` SciFact abstracts via cached `all-MiniLM-L6-v2`)

## Summary

| # | Priority | Investigation | Key Finding | Verdict |
|---|---|---|---|---|
| **Q1** | Critical | Autonomous migration controller (synthetic + **real SciFact PCA-64D**) | Active coverage achieves **`64/64` full rank & migrates** in **`102`** synthetic examples (`σ_min = 0.350`, `core = 0.315`) and **`106`** real SciFact examples (`σ_min = 0.252`, `core = 0.346`, `rare = 0.309`), vs `passive_uniform` stalling at `57/64` and `54/64` (`migrated = False`) and `passive_subspace` stuck at `48/64` (`core = 13.653 / 14.232`). | **Pass (real embeddings validated)** |
| **Q2** | Critical | Equal-**peak** memory reversible branching (`peak ≤ 4`, `4,608 B`) | `cusum_reversible_peak4` stays strictly within `4,608 B` (`assert` verified), rejects **`2/2` bursts**, and achieves `err = 0.726` (vs `peak5 = 0.723`, `static = 1.167`). `naive_spawn_peak4` gets lower `err = 0.647` with more churn (`10` spawns, `7` evictions vs `6` prom, `4` evictions). | **Pass** |
| **Q3** | High | Two-stage source-cluster dedup → robust median GLS | **Solves Round 63 Q3's echo failure:** `clus_GLS` cuts `repeated_misinfo_echo` **`6.06×`** vs R63 `emp_reg_gls` (`7.799 → 1.288`, oracle `0.934`), `unbiased_corr_hetero` **`2.18×`** (`2.671 → 1.223`, oracle `0.958`), AND improves `repeated_accurate` (**`0.124 → 0.046`**, oracle `0.028`). | **Pass** |
| **Q4** | High | Delayed calibration **without privileged initial labels** | Starting strictly from label-free `U_geom_live` (**`0` labels at `t=0`**) + delayed sparse audit (`delay = 30`), `cold_hybrid` achieves **`mean_AUC = 0.981` (`err = 0.264`)** at `10%` labels, **`0.984` (`0.263`)** at `25%`, and **`0.991` (`0.199`)** at `50%` (vs `cold_dyn = 0.676–0.765`). | **Pass** |

---

## Q1 — Autonomous Migration Controller Covering Missing Dimensions

Detects unsupported directions from the empirical SVD of selected alignment examples `X_cur`, selects pool candidates maximizing residual energy `‖(I − P_sup) x‖²`, and **defers migration** until `rank == 64` and `σ_min ≥ τ_σ`.

### (a) Synthetic 64D shifted pool (`τ_σ = 0.35`, `budget_max = 128`)

| Mode | Selected | Migrated | Supported Rank | `σ_min` | `core_err` | `rare_err` | Dual OK |
|---|---:|---|---:|---:|---:|---:|---|
| `passive_subspace` | `128` | `False` | `48/64` | `0.000` | `13.653` | `1.052` | `False` |
| `passive_uniform` | `128` | `False` | `57/64` | `0.059` | `0.323` | `0.355` | `True` |
| **`active`** | **`102`** | **`True`** | **`64/64`** | **`0.350`** | **`0.315`** | **`0.356`** | **`True`** |

### (b) Real SciFact abstract embeddings (`320` docs, `all-MiniLM-L6-v2` → PCA-64D, `τ_σ = 0.25`)

| Mode | Selected | Migrated | Supported Rank | `σ_min` | `core_err` | `rare_err` | Dual OK |
|---|---:|---|---:|---:|---:|---:|---|
| `passive_subspace` | `128` | `False` | `48/64` | `0.000` | `14.232` | `1.051` | `False` |
| `passive_uniform` | `128` | `False` | `54/64` | `0.021` | `0.486` | `0.308` | `True` |
| **`active`** | **`106`** | **`True`** | **`64/64`** | **`0.252`** | **`0.346`** | **`0.309`** | **`True`** |

On real scientific embeddings with a shifted topic pool, active coverage raises `σ_min` **`12×`** (`0.021 → 0.252`) in `22` fewer alignment pairs than uniform sampling, and is the only controller that certifies safe migration before the budget expires.

---

## Q2 — Reversible Branching Under Strict Equal Peak Memory (`peak ≤ 4`, `4,608 B`)

| Method | Peak Doms / Bytes | Spawns / Prom | Discarded (Bursts) | Evictions | Mean Pred Err |
|---|---:|---:|---:|---:|---:|
| `static_single_F` | `1` / `1,152 B` | `0` | `0` | `0` | `1.1667` |
| `naive_spawn_peak4` | `4` / `4,608 B` | `10` | `0` | `7` | **`0.6472`** |
| **`cusum_reversible_peak4`** | **`4` / `4,608 B`** | `6` | `3` (**`2/2` bursts**) | `4` | `0.7263` |
| `cusum_reversible_ref_peak5` | `5` / `5,760 B` | `6` | `3` (**`2/2` bursts**) | `3` | `0.7234` |

Enforcing the strict `peak ≤ 4` budget (`3` permanent + `1` reserved reversible slot) costs only `+0.003` mean prediction error relative to `peak = 5` (`0.7263` vs `0.7234`), while preserving full burst rejection (`2/2`).

---

## Q3 — Independent-Source Reliability & Correlated Misinformation Suppression

Two-stage estimator:
1. **Source-graph clustering** (connected components at `cos(s_i, s_j) > 0.55`) collapses correlated echo clusters into a single super-source representative.
2. **Coordinate-wise median centering → inverse-variance GLS** weights independent clusters by reliability.

| Scenario (`K=16`, `d=32`, `n_q=100`) | Clusters | `naive_equal` | `r63_emp_reg` | `clus_dedup_avg` | **`clus_robust_gls`** | `oracle_gls` |
|---|---:|---:|---:|---:|---:|---:|
| **`repeated_accurate`** (`12` low-noise + `4` noisy) | `9.2` | `0.193` | `0.124` | `0.263` | **`0.046`** | `0.028` |
| **`repeated_misinfo_echo`** (`12` biased echo + `4` indep) | `4.1` | `7.476` | `7.799` | `1.541` | **`1.288`** | `0.934` |
| **`unbiased_corr_hetero`** (`12` corr + `4` indep) | `3.9` | `2.533` | `2.671` | `1.204` | **`1.223`** | `0.958` |

One single estimator now simultaneously preserves repeated accurate evidence (`0.046`) and suppresses repeated biased misinformation (`1.288`, **`6.06× ↓`** vs Round 63's `emp_reg_gls`).

---

## Q4 — Delayed Evidence Calibration Without Privileged Initial Labels

Zero ground-truth labels at `t = 0`. Baselines: `blind` (`mean_AUC = 0.500`, `fact_err = 0.656`), `pure_unsup` (`mean_AUC = 0.929`, `ep3_AUC = 0.775`, `fact_err = 0.285`).

| `p_label` (`delay = 30`) | `cold_dynamic` Mean AUC / Ep3 / Fact Err | **`cold_hybrid`** Mean AUC / Ep3 / Fact Err |
|---:|---:|---:|
| **`0.10`** | `0.676` / `0.797` / `0.426` | **`0.981` / `0.924` / `0.264`** |
| **`0.25`** | `0.677` / `0.799` / `0.427` | **`0.984` / `0.938` / `0.263`** |
| **`0.50`** | `0.765` / `0.924` / `0.366` | **`0.991` / `0.966` / `0.199`** |

Eliminating privileged initial labels completely preserves performance: `cold_hybrid` dominates both `pure_unsup` and `cold_dynamic` across every label coverage tested, reaching **`mean_AUC = 0.991` (`fact_err = 0.199`)** at `50%` delayed audit coverage.

## Reproducibility

```bash
PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ~/clutch-venv/bin/python research_round64.py
```

Historical baselines (`runs/`, `runs_v3/A4/`, `runs_v3/ledger.csv`) were not modified.
