# Research Round 54 — Dynamic Expansion (`R13`), Self-Correcting Memory (`R17`), Attractor Dynamics (`R19`), and Reversible Branching (`R11`)

- **Parent commit:** `feee14c99d0a17b5271051e18d4dcfb43ab51910` (Round 53)
- **Script:** [`research_round54.py`](../research_round54.py)
- **Artifact:** [`runs_v3/research_round54/results.json`](../runs_v3/research_round54/results.json)
  (`results.json` SHA-256: `59fba5265f2335d3751f9170b1da1bc2ea215e5255fd00b23e0bf7641b2170bf`, verified against [`MANIFEST.sha256`](../runs_v3/research_round54/MANIFEST.sha256))
- **Elapsed runtime:** `0.11 s`

## Summary

| ID | Investigation | Key Finding | Verdict |
|---|---|---|---|
| **R13** | **Dynamic dimensional expansion** (`4→8→12→16` in `d=32`) | Residual drops **`0.4830 → 0.0576` (`8.4×`)**, final rank **`15`** (`true=16`), **`11` true expansions, `0` false expansions**, original-subspace disruption **`5.26e-16`**. | **Closed** |
| **R17** | **Self-correcting memory** (`ρ=0.75` correlated keys) | Covariance-aware `C^{-1}` correction cuts collateral damage **`2.56×`** (`0.5435 → 0.2127`, `target_err=1.64e-07`); downstream propagation `A→{B,C,D}` drops **`1.8742 → 1.64e-07`**. | **Closed** |
| **R19** | **Geometric attractor dynamics** (`10%–90%` corruption) | **`100%` recovery through `50%` corruption** (`78.3%` at `75%`, `46.7%` at `90%`), **`0.0%` spurious attractors**, contractive Jacobian **`ρ = 0.5002 < 1`**. | **Closed** |
| **R11** | **Reversible memory branching** (`2..64` branches, ranks `1..16`) | Exact rollback **`2.29e-17`–`2.78e-17`**, **`8.0×` memory savings** at rank `4` (`256 KiB` vs `2,048 KiB` for `64` branches). | **Closed** |

---

## R13 — Dynamic Dimensional Expansion (`d = 32`, `T = 800`, 8 Isolated Noise Spikes)

| Metric | Fixed rank `4` | Dynamic expanding |
|---|---:|---:|
| Mean residual energy | `0.4830` | **`0.0576`** (`8.4× ↓`) |
| Final rank (true = `16`) | `4` | **`15`** |
| True / False expansions | — | **`11 / 0`** |
| Max old-subspace disruption `‖P_dyn U_orig − U_orig‖_F` | `0.00` | **`5.26e-16`** |

---

## R17 — Self-Correcting Memory (`d = 24, dv = 8, ρ = 0.75`)

| Method | Target error | Collateral damage | Downstream `A→{B,C,D}` error |
|---|---:|---:|---:|
| `naive` rank-1 | `1.87e-06` | `0.5435` | `1.8742` (stale) |
| **`cov_aware` (`C^{-1}`)** | **`1.64e-07`** | **`0.2127`** (`2.56× ↓`) | **`1.64e-07`** (repaired) |

---

## R19 — Geometric Attractor Dynamics (`d = 32, n_mem = 6, η = 0.5, ρ(J) = 0.5002`)

| Corruption | Recovery acc | Spurious rate | Mean iters |
|---:|---:|---:|---:|
| `10%` | **`1.000`** | `0.000` | `14.0` |
| `25%` | **`1.000`** | `0.000` | `15.4` |
| `50%` | **`1.000`** | `0.000` | `16.9` |
| `75%` | `0.783` | `0.000` | `17.8` |
| `90%` | `0.467` | `0.000` | `18.0` |

---

## R11 — Reversible Memory Branching (`d = 64`, Rank `4` Summary)

| Branches | Rollback rel err | Branch bytes | Full-copy bytes | Savings |
|---:|---:|---:|---:|---:|
| `2` | `2.78e-17` | `8.0 KiB` | `64.0 KiB` | **`8.0×`** |
| `8` | `2.74e-17` | `32.0 KiB` | `256.0 KiB` | **`8.0×`** |
| `32` | `2.64e-17` | `128.0 KiB` | `1,024.0 KiB` | **`8.0×`** |
| `64` | `2.34e-17` | `256.0 KiB` | `2,048.0 KiB` | **`8.0×`** |

---

## Reproducibility

```bash
PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ~/clutch-venv/bin/python research_round54.py
```

Historical baselines (`runs/`, `runs_v3/A4/`, `runs_v3/ledger.csv`) were not modified.
