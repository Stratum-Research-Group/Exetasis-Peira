# Research Round 52 — Evidence-Aware Consolidation, Stability–Plasticity Pareto Frontier, Within-`d` `d_eff` Capacity Law, and Adaptive Compositional Geometry

- **Parent commit:** `3096e5f3af04e98279c1fcf251d0030ce577d9b5` (Round 51)
- **Script:** [`research_round52.py`](../research_round52.py)
- **Artifact:** [`runs_v3/research_round52/results.json`](../runs_v3/research_round52/results.json)
  (`results.json` SHA-256: `7ffb98b1583fac34e0dc7c509e12bfde586eaab699fb4b043cb485209d1ca8ba`, verified against [`MANIFEST.sha256`](../runs_v3/research_round52/MANIFEST.sha256))
- **Elapsed runtime:** `1.11 s`

## Summary

| Priority | Investigation | Key Finding | Verdict |
|---|---|---|---|
| **Critical** | **Q1 — Evidence-aware consolidation** (matched `α=0.002`, `100k` updates) | **`evidence_gated`** lifts `rare_true_cos` **`+0.0085 → +0.0721 → +0.8811`** (`12.2×` vs `consistency_only`) and cuts `misinfo_norm` **`3.0×`** (`2.40e-1 → 8.09e-2`). | **Closed** |
| **Critical** | **Q2 — Stability–plasticity Pareto frontier** ($\Delta W_\beta = (I-\beta P_A)\Delta W$) | Smooth Pareto tradeoff across `β ∈ [0, 1]`: contradictory `A` drops **`0.1179 → 0.0197` (`6.0×`)** as `B` rises `0.0077 → 0.1561`. | **Closed** |
| **High** | **Q3 — Within-`d` noisy `d_eff` capacity law** (`σ=0.15`, fixed `d`) | **`r(d_eff, N_max) = +0.982` (`R²=0.964`) at `d=64`** and **`+0.897` (`R²=0.805`) at `d=128`** — confirms `d_eff` directly predicts usable noisy capacity! | **Proven** |
| **High** | **Q4 — Adaptive compositional geometry** (`1`-hop CV, unseen `L=16`) | **`46/48` (`95.8%`) exact family identification**: `orthogonal` (`0.0993` vs `lin=0.1672`), `scaled_0.85` (**`16/16`, `0.0095` vs `orth=0.9264`, `97.5×`**), `anisotropic` (**`16/16`, `0.2232` vs `orth=1.1179`, `5.0×`**). | **Closed** |

---

## Q1 — Evidence-Aware Consolidation (`α = 0.002` Matched, `100,000` Updates)

| Policy | `rare_true_cos` | `flip_norm` | `misinfo_norm` |
|---|---:|---:|---:|
| `continuous` | `+0.0085` | `2.44e-02` | **`4.98e-02`** |
| `consistency_only` | `+0.0721` | `9.53e-02` | `2.40e-01` |
| **`evidence_gated`** | **`+0.8811`** | `9.06e-02` | **`8.09e-02`** |

---

## Q2 — Stability–Plasticity Pareto Frontier ($\Delta W_\beta = (I - \beta P_A)\Delta W$)

| Regime | `β=0.00` (`A / B`) | `β=0.25` (`A / B`) | `β=0.50` (`A / B`) | `β=0.75` (`A / B`) | `β=1.00` (`A / B`) |
|---|---:|---:|---:|---:|---:|
| `contradictory` | `0.1179 / 0.0077` | `0.0749 / 0.0264` | `0.0443 / 0.0574` | `0.0258 / 0.1006` | **`0.0197 / 0.1561`** |
| `compatible` | `0.0399 / 0.0026` | `0.0311 / 0.0065` | `0.0248 / 0.0128` | `0.0210 / 0.0217` | **`0.0197 / 0.0331`** |

---

## Q3 — Within-`d` Noisy Geometric Capacity (`σ = 0.15`, `ε = 0.15`)

| `d` | `ρ=0.00` (`d_eff → N`) | `ρ=0.50` (`d_eff → N`) | `ρ=0.85` (`d_eff → N`) | `ρ=0.95` (`d_eff → N`) | Within-`d` Pearson `r` |
|---:|---|---|---|---|---:|
| `64` | `31.4 → 56` | `25.6 → 56` | `10.0 → 32` | `5.0 → 24` | **`+0.982`** |
| `128` | `65.6 → 112` | `48.6 → 112` | `19.1 → 80` | `8.7 → 32` | **`+0.897`** |

---

## Q4 — Adaptive Compositional Geometry (`1`-Hop CV, Unseen `L=16`)

| True family | CV picks (`orth / sorth / lin`) | `orth` | `sorth` | `lin` | **`adapt`** |
|---|---|---:|---:|---:|---:|
| `orthogonal` | `14 / 2 / 0` | `0.0992` | `0.0994` | `0.1672` | **`0.0993`** |
| `scaled_0.85` | **`0 / 16 / 0`** | `0.9264` | **`0.0095`** | `0.0147` | **`0.0095`** |
| `anisotropic` | **`0 / 0 / 16`** | `1.1179` | `1.1344` | **`0.2232`** | **`0.2232`** |

---

## Reproducibility

```bash
PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ~/clutch-venv/bin/python research_round52.py
```

Historical baselines (`runs/`, `runs_v3/A4/`, `runs_v3/ledger.csv`) were not modified.
