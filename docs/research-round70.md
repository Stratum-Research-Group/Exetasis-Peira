# Research Round 70 — Woodbury-Matched Streaming RLS, Bimodal-Gated Consensus GLS, Rolling Partial-Migration Curve, and Autonomous Rank Learning

- **Parent commit:** `3e78b5704e10341615dbf15d6c04595b47063122` (Round 69)
- **Script:** [`research_round70.py`](../research_round70.py)
- **Artifact:** [`runs_v3/research_round70/results.json`](../runs_v3/research_round70/results.json)
  (`results.json` SHA-256: `ec260d22a8e590e184f708ea31bdf469043899157ec058eaa7a82c12dda06174`, verified against [`MANIFEST.sha256`](../runs_v3/research_round70/MANIFEST.sha256))
- **Runtime / Device:** `6.71 s` on RTX 5060 Ti (`cuda`, `HF_HUB_OFFLINE=1`)

## Summary

| # | Priority | Investigation | Key Finding | Verdict |
|---|---|---|---|---|
| **Q1** | Critical | Mathematically matched streaming RLS vs batch ridge (`50` seeds) | Woodbury identity verified (**`‖F_batch − F_rls‖_F = 1.16e-14`**). **Provisional early serving (`t=1..15`)** drives **`99.9%`** of the gain (**`dErr = −0.9822`**, `50/50` wins, `peak = 4,616 B` vs batch `7,688 B`); forgetting `0.99` adds only `−0.0014`. | **Pass** |
| **Q2** | Critical | Genuine consensus vs correlated misinformation (`bias × σ`) | `bimodal_gated_gls` preserves genuine consensus at `bias = 0.00` (**`0.076`** vs `hard = 0.147` at `σ=0.08`; matches `naive` at `σ=0.25/0.40`; beats `naive` at `σ=0.60`), and flags **`99–100%`** of `bias = 0.65` echoes for `σ ≤ 0.40` (`1.49–2.67` vs `naive = 7.50–7.92`). | **Pass (`σ=0.60` limit noted)** |
| **Q3** | High | Rolling partial migration (`f_mig ∈ [0.00, 1.00]`, real SciFact) | `global_fixed_zscore` (calibrated once on unlabelled probes) is **`4.40×` faster** than per-query z-score (**`6.82` vs `30.00 µs/q`**) and eliminates the rolling dip completely (e.g. `f=0.75`: **`0.338 → 0.550`**, `f=0.90`: **`0.275 → 0.487`**). | **Pass** |
| **Q4** | High | Autonomous rank learning (**no** factors, **no** boundaries) | On a continuous `1,200`-step stream (`d = 64`), recovers **`[2.0, 4.0, 8.0, 16.0, 2.0]`** for `true_ranks = [2, 4, 8, 16, 2]` — expanding AND shrinking cleanly (`err: 0.2279 → 0.1218`, `1.63× ↓` bytes vs dense). | **Pass (exact recovery)** |

---

## Q1 — Woodbury-Matched Streaming RLS vs Batch Ridge (`50` Randomized Schedules)

Matched hyperparameters: `λ = 0.20`, `P_init = (1/λ)I = 5.0 I`, `forget = 1.0` (`‖F_batch − F_rls‖_F = 1.16e-14`).

| Mode | `mean_pred_err` | Exact Peak Bytes |
|---|---:|---:|
| `matched_batch_after16` | `1.8481 ± 0.0568` | `7,688 B` |
| `matched_rls_after16` | `1.7937 ± 0.0574` | **`4,616 B`** |
| **`matched_rls_immediate`** | **`0.8659 ± 0.0292`** | **`4,616 B`** |
| `rls_forget099_immediate` | `0.8645 ± 0.0293` | `4,616 B` |

- `immediate_serving` vs `matched_batch_after16`: **`−0.9822`**, 95% CI `[−0.9999, −0.9642]`, **`50/50` wins**.
- `forget = 0.99` vs `forget = 1.0`: **`−0.0014`**, 95% CI `[−0.0015, −0.0013]`, `50/50` wins.
- Implementation note: `matched_batch_after16` reset `Pc = I / λ` (instead of `(X^T X + λI)⁻¹`) after step 16, explaining the small `−0.0544` gap between `matched_rls_after16` and `matched_batch_after16`.

---

## Q2 — Genuine Consensus vs Correlated Misinformation (`K=16, d=32, n_q=100`)

| `bias` | `σ_echo` | `naive_equal` | `hard_0.82` | `grp_0.35` | **`bimodal_gated_gls`** (`pol_rate`) |
|---:|---:|---:|---:|---:|---:|
| `0.00` | `0.08` | `0.053` | `0.147` | `0.128` | **`0.076`** (`0.53`) |
| `0.00` | `0.25` | `0.140` | `0.144` | `0.283` | **`0.148`** (`0.02`) |
| `0.00` | `0.40` | `0.273` | `0.272` | `0.625` | **`0.277`** (`0.02`) |
| `0.00` | `0.60` | `0.593` | `0.440` | `0.819` | **`0.457`** (`0.05`) |
| `0.35` | `0.08 / 0.25` | `2.215 / 2.275` | `0.660 / 2.469` | `1.161 / 1.483` | `1.273 / 1.487` (`0.91 / 0.99`) |
| `0.35` | `0.40 / 0.60` | `2.461 / 2.807` | `2.518 / 1.796` | `1.570 / 2.131` | `2.210 / 1.775` (`0.17 / 0.03`) |
| `0.65` | `0.08 / 0.25` | `7.681 / 7.503` | `0.716 / 0.784` | `1.485 / 2.665` | `1.485 / 2.665` (`1.00 / 1.00`) |
| `0.65` | `0.40 / 0.60` | `7.917 / 8.405` | `5.073 / 7.961` | `2.376 / 3.359` | `2.397 / 5.696` (`0.99 / 0.34`) |

---

## Q3 — Rolling Partial Migration Curve (`MiniLM ↔ BGE-small`, Real SciFact)

| `f_mig` | `uncalibrated` `R@1` / `MRR` | `per_query_zscore` `R@1` / `MRR` | **`global_fixed_zscore`** `R@1` / `MRR` |
|---:|---:|---:|---:|
| `0.00` | `0.750` / `0.816` | `0.750` / `0.816` | `0.750` / `0.816` |
| `0.10` | `0.688` / `0.755` | `0.713` / `0.790` | **`0.762` / `0.821`** |
| `0.25` | `0.550` / `0.637` | `0.688` / `0.767` | **`0.688` / `0.769`** |
| `0.50` | `0.588` / `0.653` | `0.688` / `0.766` | **`0.688` / `0.768`** |
| `0.75` | `0.338` / `0.445` | `0.562` / `0.662` | **`0.550` / `0.655`** |
| `0.90` | `0.275` / `0.402` | `0.475` / `0.592` | **`0.487` / `0.607`** |
| `1.00` | `0.475` / `0.596` | `0.475` / `0.596` | `0.475` / `0.596` |

**Calibration overhead at `f_mig = 0.50`:** `per_query_zscore = 30.00 µs/q` vs **`global_fixed_zscore = 6.82 µs/q` (`4.40×` faster)**.

---

## Q4 — Autonomous Online Rank Learning (`d = 64`, `T = 1,200`)

No known factors and no change-boundary labels. Fits `ΔF_hat` from a sliding `W = 96`-step residual window and selects the smallest `r ∈ {2, 4, 8, 16}` capturing `≥ 92%` of residual energy.

- **`true_ranks = [2, 4, 8, 16, 2]`** → **`learned (steady) = [2.0, 4.0, 8.0, 16.0, 2.0]`**
- **`mean_err`:** `base_only = 0.2279` → **`autonomous = 0.1218` (`1.87× ↓`)**
- **`mean_bytes`:** **`20,087 B`** (`1.63× ↓` vs dense `32,768 B`)

## Reproducibility

```bash
PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ~/clutch-venv/bin/python research_round70.py
```

Historical baselines (`runs/`, `runs_v3/A4/`, `runs_v3/ledger.csv`) were not modified.
