# Research Round 61 — Dynamic Evidence Calibration, Continuous Temporal Domain Discovery, Multi-Observation Reconstruction, and Budgeted Migration

- **Parent commit:** `5282fa2a2a98b2727a8dfc510dff196340b964f8` (Round 60)
- **Script:** [`research_round61.py`](../research_round61.py) (SHA-256: `2172ebe8b00e7e49e33aeeecfc86d32fc002efd9e176accb6ad3e3bc8e57e4ea`)
- **Artifact:** [`runs_v3/research_round61/results.json`](../runs_v3/research_round61/results.json)
  (`results.json` SHA-256: `0579067d91b8325b024346a132ac8a62a5618067cb909b70900bd28fafc1dbaa`, verified against [`MANIFEST.sha256`](../runs_v3/research_round61/MANIFEST.sha256))
- **Elapsed runtime:** `1.59 s`

## Summary

| # | Priority | Investigation | Key Finding | Verdict |
|---|---|---|---|---|
| **Q1** | Critical | Dynamic evidence calibration (`R9+R17`) | `static_R9_frozen` collapses under epoch drift (**`mean_AUC = 0.459`, `F1 = 0.000`**). `dynamic_recal_R9` recovers to **`ep2 AUC = 0.999 / F1 = 0.857`** and **`ep3 AUC = 0.973 / F1 = 0.867`**. `unsupervised_U_geom_live` holds the best overall **`mean_AUC = 0.935`** and lowest **`mean_all_fact_err = 0.330`**. | **Pass** |
| **Q2** | Critical | Continuous temporal domain discovery (`E_m, p_m, H_t`) | On a `1,200`-step boundary-free stream of `4` completely overlapping 12D domains (`D0→D1→D2→D3→D0→D2`), `λ = 0.50` discovers **exact `4/4` domains**, reuses **both revisits (`2/2`)**, cuts error **`2.32×`** vs `static_single_F` (`0.484` vs `1.124`), and concentrates entropy `H_t` sharply at switch boundaries. | **Pass (`λ` sensitivity documented)** |
| **Q3** | High | Multi-observation reconstruction (`R13+R15+R20`) | At `σ = 0.50`, `K = 1` gives `top1_nn_recall = 0.000` (`mse = 1.494`). `K = 16` independent observations recover **`0.537` (`mse = 0.122`, `12.2× ↓`)** at **`7.11×` scan reduction** via `adaptive_avg_r20`. | **Pass** |
| **Q4** | High | Full-rank migration optimisation (`R14+R18`) | Raising alignment pairs `48 → 64` eliminates the noisy Procrustes floor (`core: 14.871 → 0.513`, `rare: 0.996 → 0.034`). Minimum dual-budget solution (`core ≤ 2.0, rare ≤ 0.8`): **`n_align = 64, k = 12, 6,144 B`** (`2.67×` smaller than full `16,384 B` matrix), with `core = 0.517`, `rare = 0.338`. | **Pass** |

---

## Q1 — Dynamic Evidence Calibration as Memory Evolves

Four sequential epochs (`60` updates each, `240` total). At each epoch boundary, a different fact flips truth value, witness noise increases (`0.10 → 0.18 → 0.26 → 0.30`), stale age shrinks (`18 → 11 → 8 → 6.5`), and echo-chamber source noise increases (`0.25 → 0.45 → 0.60 → 0.72`). All features `(R, D, C, A, E)` are recomputed against the **live evolving memory `M_t`**. Epoch `0` bootstraps the audit buffer; evaluation reports epochs `1–3` and stream-average error across **all 12 base facts** (eliminating Round 60's final-step overwrite artifact).

| Mode | Ep1 AUC / F1 | Ep2 AUC / F1 | Ep3 AUC / F1 | Mean AUC (1–3) | Mean All-Fact Err |
|---|---:|---:|---:|---:|---:|
| `blind_R17` | `0.500` / `0.400` | `0.500` / `0.400` | `0.500` / `0.400` | `0.500` | `0.666` |
| `static_R9_frozen` | `0.567` / `0.000` | `0.410` / `0.000` | `0.400` / `0.000` | `0.459` | `0.439` |
| `dynamic_recal_R9` | `0.567` / `0.000` | **`0.999` / `0.857`** | **`0.973` / `0.867`** | `0.846` | `0.415` |
| **`unsupervised_U_geom_live`** | **`0.990` / `0.698`** | `0.978` / `0.638` | `0.839` / `0.605` | **`0.935`** | **`0.330`** |

- A **frozen** epoch-0 verifier completely collapses (`0/15` verified accepted in epochs 1–3).
- **Dynamic sliding-window recalibration** restores strong discrimination immediately after epoch 1 (`ep2 AUC = 0.999`, `ep3 AUC = 0.973`, `ep3 bad_rejected = 43/45`).
- The **label-free** geometric score (`unsupervised_U_geom_live`) stays robust across drift (`mean_AUC = 0.935`) and achieves the lowest overall fact error (`0.330`), though its precision-recall degrades modestly by epoch 3 (`0.839`) as noise and echo-chamber drift intensify.

---

## Q2 — Continuous Temporal Domain Discovery (`E_m, p_m, H_t`)

Implements the exact proposed adaptive temporal identification equations on a `1,200`-step boundary-free stream across `4` completely overlapping norm-preserving 12D domains (`D0 → D1 → D2 → D3 → D0 → D2`, `200` steps each), seeding **only `D0`** at `t = 0`:

$$E_m(t) = \lambda E_m(t-1) + (1-\lambda)\|x_t - F_m x_{t-1}\|^2$$
$$p_m(t) = \frac{\exp[-\beta E_m(t)]}{\sum_j \exp[-\beta E_j(t)]}, \qquad H_t = -\sum_m p_m(t)\log p_m(t).$$

Novelty spawning uses a causal baseline-relative threshold `τ_auto = max(6 · e0_baseline, 0.50)` and spawns from a clean `16`-step post-switch buffer (with `20`-step cooldown).

### Baselines vs adaptive discovery

| Method | Domains Discovered | Mean Pred Err | Reduction vs Single `F` |
|---|---:|---:|---:|
| `static_single_F` (online RLS) | `1` | `1.1245` | `1.00×` |
| `fixed_2_domain_soft` | `2` | `1.3581` | `0.83×` |
| `entropy_triggered_spawn` (`λ=0.80, β=4.0`) | `6/4` | `0.5086` | `2.21× ↓` |
| **`entropy_triggered_spawn` (`λ=0.50, β=2.0`)** | **`4/4`** | **`0.4837`** | **`2.32× ↓`** |

### `(λ, β)` ablation

| `λ` | `β` | Domains | Mean Pred Err | `H_boundary / H_stationary` | Revisits Reused (`D0`, `D2`) |
|---:|---:|---:|---:|---:|---:|
| **`0.50`** | **`2.0`** | **`4`** | **`0.4837`** | `>1e6×` (near-zero stationary `H`) | **`2/2`** |
| **`0.50`** | **`4.0`** | **`4`** | **`0.4840`** | `>1e6×` | **`2/2`** |
| **`0.50`** | **`8.0`** | **`4`** | **`0.4839`** | `>1e6×` | **`2/2`** |
| `0.80` | `2.0` | `6` | `0.5111` | `0.74×` | `2/2` |
| `0.80` | `4.0` | `6` | `0.5086` | `0.63×` | `2/2` |
| `0.80` | `8.0` | `6` | `0.5067` | `0.56×` | `2/2` |
| `0.90` | `2.0` | `6` | `0.5364` | `0.33×` | `2/2` |
| `0.90` | `4.0` | `6` | `0.5370` | `0.22×` | `2/2` |
| `0.90` | `8.0` | `6` | `0.5376` | `0.19×` | `2/2` |

`λ` controls the critical memory-lag tradeoff: at `λ = 0.50`, `E_m(t)` reacts fast enough upon revisiting `D0` (`t=800`) and `D2` (`t=1000`) to recover **exact `4/4` domains** with zero duplicates and near-zero stationary entropy (so `H_t` cleanly isolates switch boundaries). At sluggish `λ ∈ {0.80, 0.90}`, EWMA lag causes duplicate spawning on revisits (`6/4`) and keeps `H_t` elevated inside stationary segments (`H_boundary / H_stationary < 1`).

---

## Q3 — Multi-Observation Reconstruction Under Severe Noise

`32,000` normalized 32D vectors across `8` 4D regions (`80` queries per `(σ, K)`). Averaging `K` independent noisy observations (`adaptive_avg_r20`) beats per-observation score consensus (`consensus_r20`) on scan efficiency while recovering severe-noise targets where `K = 1` completely collapses:

| `σ` | `K=1` Adapt NN / MSE | `K=16` Adapt NN / MSE | Adapt Scan ↓ | `K=16` Consensus NN | Cons Scan ↓ |
|---:|---:|---:|---:|---:|---:|
| `0.50` | `0.000` / `1.494` | **`0.537` / `0.122`** | **`7.11×`** | `0.525` | `2.74×` |
| `0.75` | `0.000` / `1.562` | **`0.275` / `0.291`** | **`4.35×`** | `0.275` | `1.36×` |
| `1.00` | `0.000` / `1.805` | **`0.125` / `0.537`** | **`3.08×`** | `0.125` | `1.16×` |
| `1.50` | `0.000` / `1.858` | **`0.013` / `1.179`** | **`2.45×`** | `0.013` | `1.19×` |

---

## Q4 — Full-Rank Migration Optimisation Within Explicit Storage Budgets

`64 × 64` matrix (`full_matrix_bytes_f32 = 16,384 B`). Sweeping Procrustes alignment pair count `n_align ∈ {48, 64, 96, 128, 256, 512}` and rank `k ∈ {4, 8, 12, 16, 32, 64}` against the Round 60 dual budget (`core_err ≤ 2.0`, `rare_err ≤ 0.8`):

| `n_align` | Full (`k=64`, `16,384 B`) Std Core / Rare | Dual OK | Core-Anchored Core / Rare | Dual OK |
|---:|---:|---:|---:|---:|
| `48` | `14.871` / `0.996` | `False` | `0.947` / `1.544` | `False` |
| `64` | **`0.513` / `0.034`** | **`True`** | `0.787` / `1.148` | `False` |
| `96` | `0.292` / `0.021` | `True` | `0.483` / `0.801` | `False` |
| `128` | `0.235` / `0.016` | `True` | `0.148` / `0.024` | `True` |
| `256` | `0.169` / `0.010` | `True` | `0.095` / `0.015` | `True` |
| `512` | `0.109` / `0.007` | `True` | `0.069` / `0.010` | `True` |

- At `n_align = 48` (`< d = 64`), the Procrustes cross-covariance `Y^T X` is rank-deficient, causing the catastrophic `core_err = 14.871` floor seen in Round 60. Crossing `n_align ≥ d = 64` drops `core_err` by **`29×`** (`14.871 → 0.513`).
- **Core-anchored alignment** cuts `core_err` at `n_align = 48` (`14.871 → 0.947`) and outperforms standard Procrustes once `n_align ≥ 128` (`0.148` vs `0.235`), but degrades rare-subspace alignment at low `n_align` (`48–96`).
- **Minimum dual-budget configuration:** `n_align = 64, k = 12, storage_bytes = 6,144 B` (`2.67×` compression vs full `16,384 B`), achieving `core_err = 0.517` and `rare_err = 0.338`.

## Reproducibility

```bash
PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ~/clutch-venv/bin/python research_round61.py
```

Historical baselines (`runs/`, `runs_v3/A4/`, `runs_v3/ledger.csv`) were not modified.
