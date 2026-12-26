# Research Round 53 — Imperfect Corroboration, Geometric vs Scalar Protection, Unfamiliar-Covariance Capacity Law, and Autonomous Path Selection

- **Parent commit:** `6d9e2cba6a675441fa5d8bed67f03e63a911e37a` (Round 52)
- **Script:** [`research_round53.py`](../research_round53.py)
- **Artifact:** [`runs_v3/research_round53/results.json`](../runs_v3/research_round53/results.json)
  (`results.json` SHA-256: `e66de4bbab34978fa78b7194151293c5269fb3ec4fb7028657f4878280701ef3`, verified against [`MANIFEST.sha256`](../runs_v3/research_round53/MANIFEST.sha256))
- **Elapsed runtime:** `3.26 s`

## Summary

| Priority | Investigation | Key Finding | Verdict |
|---|---|---|---|
| **Critical** | **Q1 — Imperfect evidence corroboration** (no oracle, `100k` updates) | **2-of-3 majority vote** beats both `consistency_only` and `single_noisy` at **every `p_acc ∈ [0.60, 0.90]`**: at `0.90`, `rare_true_cos` jumps **`+0.295 → +0.894` (`3.0×`)** and `misinfo_norm` drops **`0.241 → 0.094` (`2.6× ↓`)**. | **Closed** |
| **Critical** | **Q2 — Geometric protection vs scalar dampening** (`60` pairs) | **Geometric wins on task-`B` plasticity at every setting** (`compatible full`: **`0.0320` vs `0.0617`, `1.93×`**; `contradictory full`: **`0.1551` vs `0.1852`**). Scalar achieves `A=0.0000` at `a=1.0` simply by freezing `W=W0` (zero learning). | **Closed** |
| **High** | **Q3 — Generalized `d_eff` capacity law** (`3` unfamiliar covariances, `d=64, σ=0.15`) | `power_law` **`r=+0.899`**, `two_tier` **`r=+0.884`**, `exponential` **`r=+0.957`**; **pooled `r=+0.8787` (`R²=0.7722`)**. | **Proven** |
| **High** | **Q4 — Autonomous reasoning-path selection** (`1`-hop graph, `100` unseen queries) | **`quality_scored_path`** drops corrupted-edge selection from **`94% → 0%`** and cuts multi-hop error **`10.12×`** (`0.3083 → 0.0305`). | **Closed** |

---

## Q1 — Imperfect Evidence Corroboration (`α = 0.002`, `100,000` Updates, No Oracle)

| `p_acc` | `consistency_only` (`true / mis`) | `single_noisy` (`true / mis`) | **`majority_2of3` (`true / mis`)** |
|---:|---|---|---|
| `0.60` | `+0.137 / 0.255` | `+0.192 / 0.248` | **`+0.263 / 0.240`** |
| `0.70` | `+0.168 / 0.245` | `+0.379 / 0.219` | **`+0.536 / 0.197`** |
| `0.80` | `+0.193 / 0.256` | `+0.450 / 0.209` | **`+0.667 / 0.167`** |
| **`0.90`** | `+0.295 / 0.241` | `+0.795 / 0.146` | **`+0.894 / 0.094`** |

---

## Q2 — Geometric Protection vs Scalar Dampening (`60` Pairs)

| Regime | Strength | Geometric (`A / B`) | Scalar (`A / B`) |
|---|---:|---|---|
| `contradictory` | `1.00` | `0.0199 /` **`0.1551`** | `0.0000 / 0.1852` |
| `contradictory` | `0.50` | `0.0443 /` **`0.0570`** | `0.0294 / 0.0671` |
| `compatible` | `1.00` | `0.0196 /` **`0.0320`** | `0.0000 / 0.0617` |
| `compatible` | `0.50` | `0.0245 /` **`0.0124`** | `0.0098 / 0.0224` |

---

## Q3 — Generalized `d_eff` Capacity Law (`d=64, σ=0.15`, `3` Unfamiliar Structures)

- **`power_law`:** `r = +0.899` (`d_eff=28.3→56`, `13.1→40`, `7.1→32`, `4.0→8`)
- **`two_tier`:** `r = +0.884` (`d_eff=12.9→48`, `21.1→48`, `28.3→56`, `31.6→64`)
- **`exponential`:** `r = +0.957` (`d_eff=30.9→56`, `22.5→48`, `14.7→32`, `8.8→8`)
- **Pooled:** **`r = +0.8787` (`R² = 0.7722`)**

---

## Q4 — Autonomous Reasoning-Path Selection (`100` Unseen Queries)

| Router | Mean L2 error | Bad-edge selection rate |
|---|---:|---:|
| `shortest_path` | `0.3083` | `94%` (`0.94`) |
| **`quality_scored_path`** | **`0.0305`** (`10.12× ↓`) | **`0%` (`0.00`)** |

---

## Reproducibility

```bash
PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ~/clutch-venv/bin/python research_round53.py
```

Historical baselines (`runs/`, `runs_v3/A4/`, `runs_v3/ledger.csv`) were not modified.
