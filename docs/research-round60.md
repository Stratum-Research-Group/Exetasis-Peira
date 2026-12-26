# Research Round 60 — Overlapping Temporal Domains, Indicator-Free Verification, Severe-Noise Retrieval, and Budgeted Compression-Migration

- **Parent commit:** `e7202783fbe61dc90fea33b707d87d527ee6cc52` (Round 59)
- **Script:** [`research_round60.py`](../research_round60.py) (SHA-256: `126bd312aa7acfad28ab9563407e35805bdda527ea7c064642dd168a75edfd2f`)
- **Artifact:** [`runs_v3/research_round60/results.json`](../runs_v3/research_round60/results.json)
  (`results.json` SHA-256: `59d9739f496ce86daae968cd67cecb0bac0ea01f9dc4de03989b818974ec7622`, verified against [`MANIFEST.sha256`](../runs_v3/research_round60/MANIFEST.sha256))
- **Elapsed runtime:** `0.70 s`

## Summary

| # | Investigation | Key Finding | Verdict |
|---|---|---|---|
| **Q1** | Temporal identification of completely overlapping knowledge domains (`R8+R12+R16`) | On **completely overlapping** 16D domains (`I, I, I`), static marginal clustering fails (`acc = 0.411`, `err = 1.4654`) and global `F` collapses (`err = 1.4331`). Causal temporal-residual EM recovers **`100%` domain accuracy** from the first 6 transitions (`err = 0.1990`, **`7.20× ↓` vs global**, matching oracle `0.2002`). | **Pass** |
| **Q2** | Independent evidence verification without synthetic class indicators (`R9+R17`) | All 5 signals `(R, D, C, A, E)` are computed strictly from geometry, `M`, `K=3` noisy witnesses, timestamps, and source embeddings. Held-out test: **`unsupervised_U_geom` `AUROC = 0.999`, `F1 = 0.923`** (`30/30` verified, `85/90` bad rejected); **`calibrated_R9_logistic` `AUROC = 1.000`, `F1 = 1.000`** (`30/30`, `90/90`). | **Pass (caveats noted)** |
| **Q3** | Difficult-query reconstruction under severe noise (`R13+R15+R20`) | `adaptive_margin_r20` matches exhaustive oracle `top1_nn_recall` and `recon_mse` across all `σ ∈ [0.05, 1.50]` while scaling scan reduction smoothly (`8.00× → 3.53× → 1.85× → 1.56×`). Hard 4D subspace denoising (`denoised_adaptive_r20`) **hurts** `top1_nn_recall` (`1.000 → 0.242` at `σ=0.05`). | **Pass (negative result documented)** |
| **Q4** | Compression and migration within explicit knowledge-preservation budgets (`R14+R18`) | Explicit core-budgeted `w*` controls the tradeoff cleanly (`+5%` core budget → `w*=8.3`, `rare −16.1%`; `+10%` → `w*=11.6`, `rare −29.1%`; `+20%` → `w*=15.1`, `rare −39.7%`) and Pareto-dominates `split_rank_k4`. Under noisy `48`-pair Procrustes migration, the dual budget (`core ≤ 2.0, rare ≤ 0.8`) is infeasible up to `k=24`. | **Pass (floor documented)** |

---

## Q1 — Temporal Identification of Completely Overlapping Knowledge Domains

Three distinct stable transition operators `F_0, F_1, F_2` (`0.92 × orthogonal`) generate 30 training and 30 test windows per domain (`win_len = 24`, process noise `0.05`). Test assignment for the EM router is **strictly causal** (prefix of first 6 transitions; prediction error measured on the remaining suffix).

| Regime | `d_amb / d_dom` | Global `F` Err | Static Router Acc / Err | Temporal EM Acc / Err | Oracle Err | EM vs Global |
|---|---:|---:|---:|---:|---:|---:|
| `orthogonal` | `24 / 8` | `0.1387` | `0.478` / `0.1578` | `0.633` / `0.1387` | `0.1387` | `1.00×` |
| `partial_overlap` (4D shared) | `16 / 8` | `0.7009` | `0.467` / `0.6399` | **`1.000` / `0.1379`** | `0.1386` | **`5.08× ↓`** |
| `complete_overlap` (`I, I, I`) | `16 / 16` | `1.4331` | `0.411` / `1.4654` | **`1.000` / `0.1990`** | `0.2002` | **`7.20× ↓`** |

When domains share the exact same ambient space and marginal distribution, static PCA/mean-variance clustering performs near chance (`0.411`), whereas temporal transition residuals separate all three domains cleanly (`1.000` accuracy). On `orthogonal`, `EM_acc = 0.633` reflects degenerate subspace initialization while achieving identical prediction error (`0.1387`).

---

## Q2 — Independent Evidence Verification Without Synthetic Class Indicators

No class labels or hardcoded feature values are passed to the verifier. Every feature is computed strictly from observable quantities:
- `R`: subspace novelty residual `‖(I − P_sub) k‖²`
- `D`: normalized prediction discrepancy `‖y − M k‖ / (‖y‖ + ‖M k‖ + ε)`
- `C`: empirical pairwise witness disagreement + distance of `y` to witness mean (`K = 3` noisy witnesses)
- `A`: empirical staleness `1 − exp(−mean_age / 20)` from witness timestamps
- `E`: empirical echo-chamber score (mean pairwise cosine similarity of 8D source embeddings)

Stream: `120` validation updates + `120` held-out test updates (`30` verified corrections, `30` stale contradictions, `30` noisy/out-of-subspace corruptions, `30` echo-chamber poisoned updates from correlated sources). All thresholds and logistic weights (`[−0.645, +1.345, −0.633, −0.760, −0.591]` for `R, D, C, A, E`) are fitted **strictly on the validation split**.

| Mode | Test AUROC | F1 | Verified Accepted | Bad Rejected | Target Err | Collateral Err |
|---|---:|---:|---:|---:|---:|---:|
| `blind_R17` | `0.500` | `0.400` | `30/30` | `0/90` | `0.247` | `0.592` |
| `residual_R_only` | `0.667` | `0.500` | `30/30` | `30/90` | `0.247` | `0.271` |
| `discrepancy_D_only` | `0.000` | `0.333` | `24/30` | `0/90` | `0.247` | `0.583` |
| `corroboration_C_only` | `0.598` | `0.504` | `29/30` | `34/90` | `0.247` | `0.271` |
| **`unsupervised_U_geom`** | **`0.999`** | **`0.923`** | **`30/30`** | **`85/90`** | `0.247` | `0.271` |
| **`calibrated_R9_logistic`** | **`1.000`** | **`1.000`** | **`30/30`** | **`90/90`** | `0.247` | `0.271` |

### Key findings & caveats
- `discrepancy_D_only` has `AUROC = 0.000` because a genuine correction of a planted *wrong* fact produces a large discrepancy `D` against the stale memory `M0` (consistent with its positive learned weight `+1.345`).
- In the shuffled test stream, the final update targeting `K[0]` overwrote the memory with a valid correction across all modes, so final `target_err = 0.247` does not differentiate cumulative protection on index `0` — `AUROC`, `F1`, `bad_rejected`, and `collateral_err` carry the discriminating signal.

---

## Q3 — Difficult-Query Reconstruction Under Severe Noise

`32,000` normalized 32D vectors across `8` 4D regions (`0.10` isotropic background noise per DB vector), `120` queries per noise level `σ ∈ {0.05, 0.25, 0.50, 0.75, 1.00, 1.50}`.

| `σ` | Exhaustive NN / MSE | `fixed_top1` NN / MSE | `adaptive_margin_r20` Reg / NN / MSE | Adapt Scan ↓ | `denoised_adaptive_r20` NN / MSE |
|---:|---:|---:|---:|---:|---:|
| `0.05` | `1.000` / `0.000` | `1.000` / `0.000` | `1.000` / `1.000` / `0.000` | **`8.00×`** | `0.242` / `0.127` |
| `0.25` | `0.100` / `0.552` | `0.100` / `0.517` | `0.992` / `0.100` / `0.552` | **`3.53×`** | `0.017` / `0.415` |
| `0.50` | `0.008` / `1.499` | `0.008` / `1.527` | `0.833` / `0.008` / `1.498` | **`1.85×`** | `0.000` / `1.576` |
| `0.75` | `0.000` / `1.670` | `0.000` / `1.685` | `0.667` / `0.000` / `1.664` | **`1.66×`** | `0.000` / `1.722` |
| `1.00` | `0.000` / `1.789` | `0.000` / `1.789` | `0.717` / `0.000` / `1.789` | **`1.56×`** | `0.000` / `1.822` |
| `1.50` | `0.000` / `1.918` | `0.000` / `1.955` | `0.642` / `0.000` / `1.918` | **`1.58×`** | `0.000` / `1.985` |

### Key findings
- `adaptive_margin_r20` tracks exhaustive oracle `top1_nn_recall` and `recon_mse` across every noise level while adapting scan budget automatically (`4,000 → 9,067 → 17,300 → 20,500` vectors scanned).
- Hard projection onto a region's 4D basis (`denoised_adaptive_r20`) **destroys** the `28D` residual fingerprint that distinguishes individual vectors inside the same region, dropping `top1_nn_recall` from `1.000 → 0.242` even at `σ = 0.05`.
- For `σ ≥ 0.50`, exhaustive NN itself collapses (`top1_nn_recall ≤ 0.008`), confirming an SNR ceiling rather than a routing failure.

---

## Q4 — Compression and Migration Within Explicit Knowledge-Preservation Budgets

`64 × 64` matrix (`8` core singular directions `σ ∈ [5, 10]`, `4` rare directions `σ ∈ [0.5, 0.8]`) compressed at `k = 4` (`8×`) and migrated across an unknown orthogonal rotation `Q_hat` estimated via Procrustes from `48` noisy pairs. Baseline unweighted SVD: `rare_err = 1.481`, `core_err = 17.164`. Unconstrained `w = 12.0`: `rare_err = 1.037` (`−30.0%`), `core_err = 18.959` (`+10.5%`).

### Explicit core-error budget table (`core_err ≤ (1 + ε) · svd_core`)

| Core Budget `ε` | Max Core Allowed | Optimal `w*` | Rare Error | Rare Reduction | Core Error | Core Overhead |
|---:|---:|---:|---:|---:|---:|---:|
| `+2.0%` | `17.507` | `7.8` | `1.367` | **`−7.7%`** | `17.382` | `+1.3%` |
| `+5.0%` | `18.022` | `8.3` | `1.242` | **`−16.1%`** | `18.013` | `+4.9%` |
| `+10.0%` | `18.880` | `11.6` | `1.051` | **`−29.1%`** | `18.872` | `+10.0%` |
| `+20.0%` | `20.597` | `15.1` | `0.893` | **`−39.7%`** | `20.593` | `+20.0%` |

### Split-rank comparison at identical total rank `k = 4`

| Allocation `(k_core, k_rare)` | Rare Error | Core Error |
|---|---:|---:|
| `(4, 0)` | `1.487` | `17.164` |
| `(3, 1)` | `1.250` | `18.375` |
| `(2, 2)` | `1.037` | `19.224` |
| `(1, 3)` | `0.905` | `20.548` |

Importance-weighted SVD strictly Pareto-dominates split-rank at matched rare error (`core = 18.013` vs `18.375` at `rare ≈ 1.24`; `18.872` vs `19.224` at `rare ≈ 1.04`). For a strict **dual budget** (`core ≤ 2.0, rare ≤ 0.8`), neither unweighted nor `w = 12` reaches feasibility up to `k = 24` because noisy `48`-pair Procrustes estimation (`d = 64`) imposes a migration error floor on the high-norm core subspace.

## Reproducibility

```bash
PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ~/clutch-venv/bin/python research_round60.py
```

Historical baselines (`runs/`, `runs_v3/A4/`, `runs_v3/ledger.csv`) were not modified.
