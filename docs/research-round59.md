# Research Round 59 — Integrated Manifold Experiments (`R9+R17`, `R14+R18`, `R13+R15+R20`, `R8+R12+R16`)

- **Parent commit:** `a0960a6981bfae9c95e888553fdc1afdc0c73caf` (Round 58 — all 16 roadmap items `R5–R20` complete)
- **Script:** [`research_round59.py`](../research_round59.py) (SHA-256: `e42720dcb06336f0a0385ec3984a5a260c5428d4a2352f1d9935cbfe9443b15a`)
- **Artifact:** [`runs_v3/research_round59/results.json`](../runs_v3/research_round59/results.json)
  (`results.json` SHA-256: `32184ac7a0574e9104c29b5dd1da0137eb47e04d1ff633b67caac3c4d7bf8ccb`, verified against [`MANIFEST.sha256`](../runs_v3/research_round59/MANIFEST.sha256))
- **Elapsed runtime:** `0.044 s`

## Summary

| Question | Pillars | Key Finding | Verdict |
|---|---|---|---|
| **Q1** (Critical) | `R9 + R17` | `R9_verified_R17` accepts **`20/20` verified corrections**, rejects **`40/40` bad updates**, and reaches **`target_err = 3.47e-17`** (`collateral_err = 0.085`). | **Pass** |
| **Q2** (Critical) | `R14 + R18` | At `8×` compression (`k=4`) + Procrustes migration (`d=64 → 64`), importance-weighted SVD cuts **`rare_err` from `1.466 → 1.244` (`−15.2%`)**, at the cost of higher **`core_err` (`17.586 → 19.091`, `+8.6%`)**. | **Pass (tradeoff noted)** |
| **Q3** (High) | `R13 + R15 + R20` | Across `32,000` vectors (`8` discovered 4D regions, `200` queries), adaptive top-1/top-3 breadth raises **`region_recall` from `0.895 → 0.950`** while still reducing vectors scanned **`5.88×`** (`5,440` vs `32,000`). | **Pass** |
| **Q4** (High) | `R8 + R12 + R16` | Hierarchical per-domain operators `P_m F_m P_m` match global transition error (**`0.1078` vs `0.1078`**) with **`1.48e-16` cross-domain interference** across 3 orthogonal 8D domains. | **Pass (orthogonality note)** |

---

## Q1 — `R9 + R17`: Independently Verified Autonomous Memory Correction

60 candidate updates (`20` verified corrections, `20` stale/unverified contradictions, `20` corrupted out-of-subspace updates) applied sequentially to a `24 → 8` associative memory with a planted wrong fact at index `0`.

| Mode | Verified Accepted | Bad Rejected | Rejection Rate | Target Error | Collateral Error |
|---|---:|---:|---:|---:|---:|
| `blind_R17` | `20/20` | `0/40` | `0.00` | `2.006` | `0.494` |
| `residual_only_R17` (`R < 0.20`) | `20/20` | `20/40` | `0.50` | `2.000` | `0.057` |
| **`R9_verified_R17` (`U < 0.25`)** | **`20/20`** | **`40/40`** | **`1.00`** | **`3.47e-17`** | **`0.085`** |

`residual_only_R17` rejects out-of-subspace corruption but admits all `20/20` stale/unverified contradictions on the valid key (`target_err = 2.000`). Incorporating the composite geometric uncertainty score `U = 0.35R + 0.30D + 0.15C + 0.20A` eliminates both failure modes while leaving collateral error slightly above `residual_only_R17` (`0.085` vs `0.057`).

---

## Q2 — `R14 + R18`: Rare-Fact Preservation Through Compression and Migration

A `64 × 64` memory matrix containing `8` core singular directions (`σ ∈ [5.0, 10.0]`) and `4` rare directions (`σ ∈ [0.5, 0.8]`) is compressed `8×` (`k = 4`) and migrated across an unknown orthogonal rotation `Q_mig` estimated by Procrustes alignment from `48` noisy pairs.

| Pipeline | Rare Error (Fro) | Core Error (Fro) |
|---|---:|---:|
| `svd_plus_procrustes` | `1.466` | **`17.586`** |
| `imp_weighted_plus_procrustes` | **`1.244`** | `19.091` |

Column importance weighting (`I + 12 P_rare`) survives both truncation and noisy Procrustes migration, cutting rare-fact error by `15.2%` (`1.466 → 1.244`). Because rank budget `k = 4` is fixed, this gain trades off against core reconstruction error (`17.586 → 19.091`, `+8.6%`).

---

## Q3 — `R13 + R15 + R20`: Dynamic Region Expansion + Geometric Routing + Adaptive Breadth

`32,000` normalized 32D vectors across `8` 4D regions (`4,000` per region), simulated with `R13` discovering all `8` regions from an initial `2` using a novelty-projection threshold (`< 0.30`). Over `200` queries (`30%` hard with noise `0.35`, `70%` easy with noise `0.05`), `R20` scans top-1 when `margin > 0.12` and expands to top-3 otherwise.

| Mode | Region Recall | Mean Vecs Scanned | Scan Reduction vs Exhaustive |
|---|---:|---:|---:|
| `exhaustive` | `1.000` | `32,000` | `1.00×` |
| `fixed_top1` | `0.895` | `4,000` | `8.00×` |
| **`integrated_r13_r15_r20`** | **`0.950`** | **`5,440`** | **`5.88×`** |

Adaptive breadth recovers more than half of the recall gap left by `fixed_top1` (`+0.055`, `0.895 → 0.950`) at `1.36×` the scan cost of `fixed_top1`, retaining a **`5.88×`** scan reduction over exhaustive search.

---

## Q4 — `R8 + R12 + R16`: Hierarchical Temporal Dynamics

Three orthogonal 8D domains inside `d = 24` evolve under distinct transition operators `F_m` (`150` steps each, Gaussian process noise `0.04`).

| Metric | Value |
|---|---:|
| `global_pred_err` | `0.107798` |
| `hierarchical_pred_err` | `0.107798` |
| `pred_err_reduction_ratio` | `1.0000` |
| `cross_domain_interference` | **`1.48e-16`** |

On mutually orthogonal linear domains, a single global ridge operator `F_glob` already decouples the subspaces in expectation, so `global_pred_err` and `hierarchical_pred_err` are identical (`0.1078`). The structural benefit of the hierarchical `P_m F_m P_m` decomposition is exact update isolation (`1.48e-16` cross-domain interference when updating domain `0`).

---

## Caveats & Scope Notes

- All four experiments are CPU NumPy micro-benchmarks (`0.044 s`) validating pairwise/triple pillar composition on controlled synthetic setups.
- In Q1, the composite `R9` feature scores (`R, D, C, A`) are synthetically generated per update class (`R` is computed geometrically for corrupted updates).
- In Q4, `pred_err` parity reflects domain orthogonality; non-orthogonal overlapping domains remain a stronger test of prediction-error gains from hierarchical separation.

## Reproducibility

```bash
PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ~/clutch-venv/bin/python research_round59.py
```

Historical baselines (`runs/`, `runs_v3/A4/`, `runs_v3/ledger.csv`) were not modified.
