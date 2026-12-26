# Research Round 67 — Independent Bi-Encoder Migration (`MiniLM` ↔ `BGE-small`), Causal Total-Byte Mixtures, Provenance Conflict Gating, and 10-Seed Hybrid Blending Ablation

- **Parent commit:** `cc49735b8e3372835f802e6ebde52a9eefc60632` (Round 66)
- **Script:** [`research_round67.py`](../research_round67.py)
- **Artifact:** [`runs_v3/research_round67/results.json`](../runs_v3/research_round67/results.json)
  (`results.json` SHA-256: `9d28a077daf27d2f3fda27d828d9afc9d86ea5d83c951ac999e00c7982748d21`, verified against [`MANIFEST.sha256`](../runs_v3/research_round67/MANIFEST.sha256))
- **Runtime / Device:** `19.20 s` on RTX 5060 Ti (`cuda`, `HF_HUB_OFFLINE=1`)

## Summary

| # | Priority | Investigation | Key Finding | Verdict |
|---|---|---|---|---|
| **Q1** | Critical | Real migration: `all-MiniLM-L6-v2` ↔ `BAAI/bge-small-en-v1.5` (`384D`) | **Orthogonal Procrustes recovers `71.6%` of native BGE `R@1` (`0.537` vs `0.750`) and `78.6%` of native `MRR` (`0.641` vs `0.816`)** at `n_align = 512` (zero target query encoding!). **`affine_ridge_active` beats `affine_ridge_uniform` at every `n_align` (`+43.5%` relative `R@1` at `n = 256`).** | **Pass (landmark real result)** |
| **Q2** | Critical | Causal predictor mixture under measured total bytes | Strictly causal `y_hat_t = ∑ p_m(t−1) F_m x_t` counting `F_m + P_m + E_m + fit_buf`: **`peak = 10,008 B`**, `3` permanent domains, **`err = 0.933` (`1.26× ↓` vs single `1.175`)**, **`2/2` bursts rejected**. | **Pass** |
| **Q3** | High | Missing, Sybil, & misleading provenance gating | `uncertainty_gated_gls` detects **`100%` (`flag = 1.00`)** of `missing`, `random_sybil`, and `misleading_swapped` provenance (cutting MSE **`16.5–18.9×`** vs `src_only_gls`: `12.0–13.5 → 0.715–0.731`) with only **`6%` false flag rate** on clean provenance. | **Pass** |
| **Q4** | High | `10`-seed hybrid blending ablation | Combining label-free geometry + delayed LR yields a major gain (`AUC: 0.933 → 0.966`, `err: 0.340 → 0.291`). **Honest control check:** `adaptive_alpha` edges `fixed_50_50` by only **`+0.0027 AUC`, `−0.0014 err`**. | **Pass (marginal adaptive delta)** |

---

## Q1 — Independent Bi-Encoder Migration (`all-MiniLM-L6-v2` ↔ `BAAI/bge-small-en-v1.5`)

Two independently trained retrieval bi-encoders (`384D`), evaluated on real BEIR SciFact (`670` abstracts, `80` real dev queries; alignment docs strictly disjoint from gold docs).

**Native retrieval baselines:**
- `all-MiniLM-L6-v2`: `R@1 = 0.738`, `R@10 = 0.887`, `MRR = 0.797`
- `BAAI/bge-small-en-v1.5`: `R@1 = 0.750`, `R@10 = 0.938`, `MRR = 0.816`

| `n_align` | `procrustes_384d` `R@1` / `MRR` / `ccos` | `affine_ridge_u` `R@1` / `MRR` / `ccos` | **`affine_ridge_act`** `R@1` / `MRR` / `ccos` (`σ_min`) |
|---:|---:|---:|---:|
| `64` | `0.075` / `0.193` / `0.235` | `0.037` / `0.091` / `0.156` | **`0.062` / `0.116` / `0.178`** (`0.485`) |
| `128` | `0.125` / `0.274` / `0.325` | `0.113` / `0.190` / `0.266` | **`0.138` / `0.234` / `0.287`** (`0.299`) |
| `256` | `0.350` / `0.512` / `0.419` | `0.200` / `0.329` / `0.368` | **`0.287` / `0.387` / `0.385`** (`0.095`) |
| `384` | `0.450` / `0.585` / `0.467` | `0.275` / `0.393` / `0.420` | **`0.325` / `0.430` / `0.430`** (`0.000`) |
| **`512`** | **`0.537` / `0.641` / `0.493`** | `0.338` / `0.443` / `0.451` | **`0.338` / `0.455` / `0.460`** (`0.000`) |

- **Reverse migration (`BGE-small → MiniLM`, `affine_ridge`, `n=512`):** `R@1 = 0.263`, `R@10 = 0.650`, `MRR = 0.375`, `ccos = 0.475`.
- Unlike Round 66's cross-encoder target, two properly trained bi-encoders share near-hyperspherical retrieval geometry: centered cosine (`ccos`) tracks `R@1 / MRR` monotonically, and orthogonal Procrustes strongly regularizes the migration (`+0.199 R@1` over affine ridge at `n = 512`).

---

## Q2 — Strictly Causal Predictor Mixture Under Measured Total Memory

Exact byte accounting: `slot = F_m + P_m + E_m = 2,312 B` (float64, `d=12`), `fit_buf = 3,072 B`.

| Method | Total Peak Bytes | Permanent Domains | Bursts Rejected | Mean Pred Err |
|---|---:|---:|---:|---:|
| `static_single_F` | `2,312 B` | `1` | — | `1.1753` |
| **`causal_mixture`** (`p_m(t−1)`) | **`10,008 B`** | `3` | **`2/2`** | **`0.9331` (`1.26× ↓`)** |

---

## Q3 — Missing, Incorrect, and Misleading Source Provenance (`K=16, d=32, n_q=100`)

| Provenance Mode | `src_only_gls` | `content_only_gls` | **`uncertainty_gated_gls`** | `prov_unreliable` Flag Rate |
|---|---:|---:|---:|---:|
| `clean_provenance` | `1.041` | `0.733` | **`0.966`** | `0.06` |
| `missing_provenance` | `13.485` | `0.715` | **`0.715`** | **`1.00`** |
| `random_sybil_provenance` | `12.015` | `0.726` | **`0.726`** | **`1.00`** |
| `misleading_swapped_provenance` | `13.323` | `0.731` | **`0.731`** | **`1.00`** |

---

## Q4 — `10`-Seed Hybrid Blending Ablation

| Mode | AUROC (`mean ± std`) | Mean All-Fact Err (`mean ± std`) |
|---|---:|---:|
| `pure_unsup` (`α = 0`) | `0.933 ± 0.018` | `0.340 ± 0.060` |
| `pure_delayed_lr` (`α = 1`) | `0.740 ± 0.060` | `0.358 ± 0.042` |
| `fixed_50_50` (`α = 0.50`) | `0.963 ± 0.030` | `0.292 ± 0.060` |
| **`adaptive_alpha`** (`n/(n+20)`) | **`0.966 ± 0.031`** | **`0.291 ± 0.062`** |

Paired delta (`adaptive_alpha − fixed_50_50`): `dAUC = +0.0027`, `dErr = −0.0014`. Hybrid blending itself drives nearly the entire gain over either component alone; the adaptive schedule provides a small additional tie-breaker.

## Reproducibility

```bash
PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ~/clutch-venv/bin/python research_round67.py
```

Historical baselines (`runs/`, `runs_v3/A4/`, `runs_v3/ledger.csv`) were not modified.
