# Research Round 51 — Core Manifold Pillars: Capacity (`R5`), Collision Prediction (`R6`), Consolidation (`R7`), and 16-Hop Composition (`R10`)

- **Parent commit:** `0a5c96fb5e19c82fba41d03e46533d004ffe39e6` (Round 50)
- **Script:** [`research_round51.py`](../research_round51.py)
- **Artifact:** [`runs_v3/research_round51/results.json`](../runs_v3/research_round51/results.json)
  (`results.json` SHA-256: `d221012b8d7fd9c5335f42f4c3a8cd73819accb5f117723656e7e1cf35292873`, verified against [`MANIFEST.sha256`](../runs_v3/research_round51/MANIFEST.sha256))
- **Elapsed runtime:** `1.13 s`

## Summary (`Store → Protect → Consolidate → Reason`)

| ID | Pillar | Key Finding | Verdict |
|---|---|---|---|
| **R5** | **Store — Geometric memory capacity** | Clean exact ridge inversion hits `N_max(5%) = d` at all `ρ ∈ [0.00, 0.95]` (`r(d_eff, N_max)=0.6522`, `R²=0.4254` driven by `d`). `d_eff` matters under **noisy / iterative** retrieval, not exact clean solves. | **Baseline measured** |
| **R6** | **Protect — Collision prediction `Ω(A, B)`** | **`r(Ω, dmg) = +0.8660`** (contradictory) and **`-0.9858`** (compatible). Protected update `ΔW_safe = (I - P_A)ΔW` cuts contradictory damage **`6.1×`** (`0.04830 → 7.91e-3`). | **Closed** |
| **R7** | **Consolidate — 3-tier `100k` stream** | `selective_consistency` lifts rare true retention **`0.3579 → 0.6952 → +0.9285`** (`2.6×`), but its `5×` higher write rate (`0.005` vs `0.001`) raises `repeated_false_norm` (`8.96e-2` vs `8.85e-3`). | **Partial (tradeoff diagnosed)** |
| **R10** | **Reason — Zero-leakage 16-hop composition** | Trained **ONLY on 1-hop pairs**, orthogonal Procrustes operators cut **`L=16` unseen test error by `1.80×`** (`0.1505` vs `0.2712`, `cos=0.9884` vs `0.9678`) with **`1.06e-15` norm drift** (vs `0.0738`). | **Closed** |

---

## R5 — Geometric Memory Capacity (`d ∈ {16..256}`, `ρ ∈ {0.0..0.95}`)

- Clean exact ridge fit (`reg = 1e-4`): `N_max(5%) = d` across every `(d, ρ)` tested (`16, 32, 64, 128, 256`).
- Linear fit: `N_max(5%) ≈ 1.113 * d_eff_emp + 55.66` (`r = 0.6522`, `R² = 0.4254`).
- Noisy retrieval curves (`σ = 0.10`) are stored per configuration in `results.json`.

---

## R6 — Prospective Collision Prediction (`Ω(A, B)`, `60` Pairs)

| Update type | `r(Ω, damage)` | Unrestricted `ΔMSE` | Protected `(I − P_A)ΔW` | Compat-aware |
|---|---:|---:|---:|---:|
| `contradictory` | **`+0.8660`** | `0.04830` | **`7.91e-03`** (`6.1× ↓`) | **`7.91e-03`** |
| `compatible` | **`-0.9858`** | `0.01594` | `7.91e-03` | `7.91e-03` |

---

## R7 — Autonomous 3-Tier Consolidation (`100,000` Updates)

| Policy | Rare true cosine | Repeated false norm |
|---|---:|---:|
| `continuous` | `+0.3579` | **`8.85e-03`** |
| `frequency_triggered` | `+0.6952` | `9.37e-03` |
| **`selective_consistency`** | **`+0.9285`** | `8.96e-02` |

*Note:* `selective_consistency` used `α = 0.005` vs `0.001`, explaining the higher `repeated_false_norm` during brief consecutive same-sign runs of the corrupted distractor.

---

## R10 — Zero-Leakage Compositional Memory Retrieval (`1`-Hop Only, `σ = 0.08`, `200` Unseen Vectors)

| Depth `L` | Linear L2 err | Linear cos | Linear norm drift | **Orthogonal L2 err** | **Orthogonal cos** | **Orthogonal norm drift** |
|---:|---:|---:|---:|---:|---:|---:|
| `1` | `0.0700` | `0.9976` | `0.0124` | **`0.0403`** | **`0.9992`** | **`5.62e-16`** |
| `2` | `0.0940` | `0.9957` | `0.0199` | **`0.0499`** | **`0.9987`** | **`3.64e-16`** |
| `4` | `0.1272` | `0.9923` | `0.0284` | **`0.0650`** | **`0.9978`** | **`4.12e-16`** |
| `8` | `0.1944` | `0.9829` | `0.0493` | **`0.1048`** | **`0.9943`** | **`5.50e-16`** |
| **`16`** | `0.2712` | `0.9678` | `0.0738` | **`0.1505`** | **`0.9884`** | **`1.06e-15`** |

Invalid non-invertible relation check: `orth_residual = 2.0`, `min_sv = 0.0`, `flagged_non_composable = True`.

---

## Reproducibility

```bash
PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ~/clutch-venv/bin/python research_round51.py
```

Historical baselines (`runs/`, `runs_v3/A4/`, `runs_v3/ledger.csv`) were not modified.
