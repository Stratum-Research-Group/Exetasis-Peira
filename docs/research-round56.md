# Research Round 56 — Autonomous Procrustes Repair, Correction Durability, Overlapping Attractors, and Budgeted Expansion

- **Parent commit:** `7adb19ac3ebf70d280ace6e178117d80acc4fff4` (Round 55)
- **Script:** [`research_round56.py`](../research_round56.py)
- **Artifact:** [`runs_v3/research_round56/results.json`](../runs_v3/research_round56/results.json)
  (`results.json` SHA-256: `fa3098bf288785d580661202fc21987834174665e1a9c72fd1d4c0594b304ff5`, verified against [`MANIFEST.sha256`](../runs_v3/research_round56/MANIFEST.sha256))
- **Elapsed runtime:** `0.51 s`

## Summary

| Priority | Investigation | Key Finding | Verdict |
|---|---|---|---|
| **Critical** | **Q1 — Autonomous reversible repair** (zero ground-truth access, `30` seeds) | `loc_acc = 1.000` (`90/90`). Procrustes from noisy `1`-hop probes cuts `D(A,B)` **`3.3×`** (`n=16`), **`8.7×`** (`n=24`), and **`10.5×`** (`n=32`, `0.0875 → 0.0084`, `‖T̂2−T2‖_F = 0.0669`). | **Closed** |
| **Critical** | **Q2 — Correction durability** (`100k` updates: wrong → repair → `80k` re-attack) | `pre=-1.000 → repaired=+1.000` → after `80k` re-attacks: `unprotected = -1.000` (re-corrupted) vs **`evidence_locked = +1.000`** (`100%` durable). | **Closed** |
| **High** | **Q3 — Overlapping attractor dynamics** (`ρ ∈ {0.0, 0.3, 0.6, 0.8}`, `corr=0.35`) | Both `1-step` and `iterative` hit **`1.000`** through `ρ=0.6`. At **`ρ=0.8`**, iterative softmax attractor collapses to **`0.167`** (`30.0` iters, pulled toward shared centroid) while `1-step` holds `1.000`. | **Phase boundary found** |
| **High** | **Q4 — Budgeted dynamic expansion** (hard `r_max=12` in `d=32`) | Stale-basis eviction + novelty insertion cuts residual **`0.5626 → 0.0486` (`11.58× ↓`)** within the **exact same `12`-dim budget** (`15` swaps). | **Closed** |

---

## Q1 — Autonomous Reversible Repair via Noisy 1-Hop Procrustes (`σ=0.03`, `θ=0.5`, `30` Seeds)

| `n_probes` | Localization acc | `D(A,B)` before | `D(A,B)` after | Reduction | `‖T̂2 − T2‖_F` |
|---:|---:|---:|---:|---:|---:|
| `16` | **`1.000`** | `0.0875` | `0.0265` | `3.3×` | `0.2124` |
| `24` | **`1.000`** | `0.0875` | `0.0100` | `8.7×` | `0.0803` |
| `32` | **`1.000`** | `0.0875` | **`0.0084`** | **`10.5×`** | **`0.0669`** |

---

## Q2 — Correction Durability (`100,000` Updates)

| State | `cos(M k, v_true)` |
|---|---:|
| Before repair (`20k` wrong) | `-1.000` |
| Immediately after `R17` repair | **`+1.000`** |
| After `80k` re-attack (`unprotected`) | `-1.000` |
| After `80k` re-attack (**`evidence_locked`**) | **`+1.000`** |

---

## Q3 — Overlapping Attractor Dynamics (`d=32, n_mem=6, corr=0.35, 60` Trials)

| Overlap `ρ` | `1-step` acc | `iterative` acc | Spurious | Mean iters |
|---:|---:|---:|---:|---:|
| `0.0` | `1.000` | `1.000` | `0.000` | `16.0` |
| `0.3` | `1.000` | `1.000` | `0.000` | `16.0` |
| `0.6` | `1.000` | `1.000` | `0.000` | `16.1` |
| `0.8` | `1.000` | **`0.167`** | `0.000` | `30.0` |

---

## Q4 — Capacity-Constrained Autonomous Expansion (`r_max = 12`, Shifting 8D Window in `d = 32`)

- `fixed(r=12)`: `0.5626` mean residual
- **`budgeted_dyn(r=12)`:** **`0.0486`** (**`11.58×` lower residual** at identical memory budget, `15` swaps)

---

## Reproducibility

```bash
PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ~/clutch-venv/bin/python research_round56.py
```

Historical baselines (`runs/`, `runs_v3/A4/`, `runs_v3/ledger.csv`) were not modified.
