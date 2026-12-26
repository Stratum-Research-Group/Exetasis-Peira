# Research Round 62 — CUSUM Reversible Domain Branching, Delayed Evidence Recalibration, Correlation-Aware Reconstruction, and Migration Reliability Margins

- **Parent commit:** `96f2a42ada3a6a8386aff08b4f0cc485cab77203` (Round 61)
- **Script:** [`research_round62.py`](../research_round62.py) (SHA-256: `125c58f92cef7b52a8afea433a6faebbae391e61482d8e4d80fb2cfbd880a8fb`)
- **Artifact:** [`runs_v3/research_round62/results.json`](../runs_v3/research_round62/results.json)
  (`results.json` SHA-256: `b1c492a1a24a1dc064dcd9f82c623412907aa02fc61a49c062c9bd2831bb8474`, verified against [`MANIFEST.sha256`](../runs_v3/research_round62/MANIFEST.sha256))
- **Elapsed runtime:** `0.93 s`

## Summary

| # | Priority | Investigation | Key Finding | Verdict |
|---|---|---|---|---|
| **Q1** | Critical | Adaptive temporal domain creation (`CUSUM S_t` + reversible branch) | `naive_spawn_r61` creates **`9/4`** permanent domains. `cusum_reversible_branch` creates **`5/4`**: promotes **`D1`, `D2_short`, `D3`**, discards **both bursts (`2/2`)**, and reuses **all 3 revisits (`D0`, `D1`, `D2_short`)** with zero duplicates (`err = 0.660`, `1.79× ↓` vs `static_single_F = 1.179`). | **Pass** |
| **Q2** | Critical | Delayed & incomplete evidence recalibration | Even at **`25%` label coverage** and **`30`-step delay**, `dynamic_recal_R9` recovers to **`ep3_AUC = 0.996`, `ep3_F1 = 0.897`** (vs `static = 0.341`). Label-free `unsupervised_U_geom_live` holds **`mean_AUC = 0.909`, `fact_err = 0.298`** across the full stream. | **Pass** |
| **Q3** | High | Correlation-aware reconstruction | Equicorrelated `ρ = 0.00 → 0.95` collapses `N_eff` (`16.00 → 1.05`) and `top1_nn` (`0.525 → 0.000`). On a heterogeneous **`12` echo + `4` independent** cluster, pairwise similarity deweighting cuts MSE **`4.58×`** (`1.246 → 0.272`, `top1_nn: 0.000 → 0.237`). | **Pass** |
| **Q4** | High | Migration reliability margins (`n_trials = 60` seeds) | At `n_align = 64 (= d)`, **`P_fail = 0.083`** (`core_p95 = 5.06`). Increasing to **`n_align = 80 (1.25d)`** yields **`P_fail = 0.000` (`0/60`)**, `core_p95 = 0.42`, `rare_p95 = 0.29` at **`k = 12, 6,144 B`** (`2.67×` compression). | **Pass** |

---

## Q1 — Adaptive Temporal Domain Creation via CUSUM Reversible Branch

Implements the exact proposed novelty accumulator on a `1,400`-step stream of `4` completely overlapping 12D domains including `2` random transient bursts (`12` and `15` steps), `1` short-lived genuine domain (`60` steps), and revisits to `D0`, `D1`, and `D2_short`:

$$S_t = \max\!\left(0,\; S_{t-1} + \min_m E_m(t) - \kappa\right).$$

When `S_t > h_candidate` (`6.0`), a temporary reversible branch `F_cand` fits on `16` steps and is evaluated strictly out-of-sample on the **next `16` independent steps**. It is promoted into permanent memory only if `err_cand < 0.50 · err_base` and `err_cand < 2.5 · κ`; otherwise it is discarded cleanly.

| Method | Permanent Domains (true = 4) | Mean Pred Err | Reduction vs Single `F` |
|---|---:|---:|---:|
| `static_single_F` | `1` | `1.1791` | `1.00×` |
| `naive_spawn_r61` | `9/4` | `0.5911` | `1.99× ↓` |
| **`cusum_reversible_branch`** | **`5/4`** (`4` promoted, `7` discarded) | **`0.6603`** | **`1.79× ↓`** |

### Branch decision trace (`11` opened, `4` promoted, `7` discarded)

| `t_start` | Segment | `err_cand` | `err_base` | Decision |
|---:|---|---:|---:|---|
| `10` | `D0` (warm-start transient) | `0.449` | `1.576` | `PROMOTE` (only extra domain) |
| `46`, `109` | `D0` | `1.580`, `2.227` | `0.400`, `1.235` | `DISCARD` |
| `200` | **`burst1` (12 steps)** | `23.294` | `0.080` | **`DISCARD`** |
| `400` | **`D1`** | `0.255` | `19.401` | **`PROMOTE`** |
| `600` | **`D2_short` (60 steps)** | `0.092` | `17.229` | **`PROMOTE`** |
| `660` | Revisit `D0` | `0.447` | `0.078` | **`DISCARD` (reused)** |
| `860` | **`burst2` (15 steps)** | `52.601` | `15.734` | **`DISCARD`** |
| `892` | **`D3`** | `0.194` | `17.327` | **`PROMOTE`** |
| `1075` | Revisit `D1` | `0.386` | `0.074` | **`DISCARD` (reused)** |
| `1250` | Revisit `D2_short` | `0.130` | `0.199` | **`DISCARD` (reused)** |

---

## Q2 — Delayed Evidence Recalibration With Incomplete Verification

Baselines across 4 drifting epochs (`240` updates, live features recomputed on `M_t`):
- `static_R9_frozen`: `mean_AUC = 0.341`, `ep3_AUC = 0.338`, `ep3_F1 = 0.000`, `mean_fact_err = 0.450`
- `unsupervised_U_geom_live` (zero labels): `mean_AUC = 0.909`, `ep3_AUC = 0.883`, `ep3_F1 = 0.622`, `mean_fact_err = 0.298`

| Delay `Δ` | Label Cov `p_label` | Mean AUC | Ep3 AUC | Ep3 F1 | Mean Fact Err |
|---:|---:|---:|---:|---:|---:|
| `0` | `1.00` | `0.773` | `0.991` | `0.903` | `0.402` |
| `0` | `0.25` | `0.780` | **`1.000`** | **`0.929`** | `0.364` |
| `15` | `1.00` | `0.776` | `0.987` | `0.848` | `0.412` |
| `15` | `0.25` | `0.776` | `0.994` | `0.714` | `0.410` |
| `30` | `1.00` | `0.768` | `0.969` | `0.757` | `0.415` |
| `30` | `0.25` | `0.772` | **`0.996`** | **`0.897`** | `0.368` |
| `60` | `1.00` | `0.552` | `0.970` | `0.800` | `0.427` |
| `60` | `0.25` | `0.560` | `0.994` | `0.933` | `0.419` |

Dynamic recalibration remains strong even with `25%` label coverage and `30`-step delay; only full-epoch lag (`Δ = 60`) degrades mean transition AUC (`0.552–0.560`), motivating `unsupervised_U_geom_live` as the continuous default paired with delayed recalibration.

---

## Q3 — Correlation-Aware Reconstruction From Repeated Observations

### (a) Homogeneous equicorrelated noise (`K = 16, σ = 0.50`)

| `ρ` | `N_eff = K / (1 + (K−1)ρ)` | `top1_nn_recall` | `recon_mse` |
|---:|---:|---:|---:|
| `0.00` | `16.00` | `0.525` | `0.116` |
| `0.30` | `2.91` | `0.037` | `0.820` |
| `0.60` | `1.60` | `0.013` | `1.267` |
| `0.85` | `1.16` | `0.000` | `1.405` |
| `0.95` | `1.05` | `0.000` | `1.462` |

### (b) Heterogeneous echo cluster (`12` correlated biased copies + `4` independent)

| Aggregation | `top1_nn_recall` | `recon_mse` |
|---|---:|---:|
| `naive_equal_avg` | `0.000` | `1.246` |
| **`correlation_deweighted_avg`** (pairwise cosine redundancy) | **`0.237`** | **`0.272` (`4.58× ↓`)** |

---

## Q4 — Migration Reliability Margins (`n_trials = 60` independent seeds)

`64 × 64` matrix (`τ_core = 2.0, τ_rare = 0.8`).

| `n_align` | `k = 12` (`6,144 B`) `P_fail` | `core_p95` | `rare_p95` | `k = 64` (`16,384 B`) `P_fail` | `core_p95` |
|---:|---:|---:|---:|---:|---:|
| `48` | `1.000` | `17.57` | `1.23` | `1.000` | `17.57` |
| `64` | `0.083` (`5/60`) | `5.06` | `0.39` | `0.083` (`5/60`) | `5.07` |
| **`80`** | **`0.000` (`0/60`)** | **`0.42`** | **`0.29`** | `0.000` | `0.42` |
| `96` | `0.000` | `0.35` | `0.29` | `0.000` | `0.35` |
| `128` | `0.000` | `0.27` | `0.29` | `0.000` | `0.27` |
| `192` | `0.000` | `0.21` | `0.29` | `0.000` | `0.20` |

Minimum storage by target failure probability:
- `P_fail ≤ 0.10`: `n_align = 64, k = 12, 6,144 B` (`P_fail = 0.083`, `core_p95 = 5.06`).
- `P_fail ≤ 0.05` and `P_fail ≤ 0.01`: **`n_align = 80 (1.25d), k = 12, 6,144 B`** (`0/60` failures; exact one-sided 95% Clopper–Pearson upper bound `≤ 4.87%`, so more trials are required to certify `P_fail ≤ 0.01` with 95% confidence).

## Reproducibility

```bash
PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ~/clutch-venv/bin/python research_round62.py
```

Historical baselines (`runs/`, `runs_v3/A4/`, `runs_v3/ledger.csv`) were not modified.
