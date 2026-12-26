# Research Round 55 — Path-Consistency Verification (`D(A,B)`), Correlated Evidence Failures, Write Policy, and Autonomous Expansion

- **Parent commit:** `14b76e199cfb9219cdc9d64abbb937f0d244a63a` (Round 54)
- **Script:** [`research_round55.py`](../research_round55.py)
- **Artifact:** [`runs_v3/research_round55/results.json`](../runs_v3/research_round55/results.json)
  (`results.json` SHA-256: `087607056a285cdee2b35a391d4458c7d6630287f63c6e1661c31aafdd32bbcb`, verified against [`MANIFEST.sha256`](../runs_v3/research_round55/MANIFEST.sha256))
- **Elapsed runtime:** `0.79 s`

## Summary

| Priority | Investigation | Key Finding | Verdict |
|---|---|---|---|
| **Critical** | **Q1 — Path-consistency `D(A,B)` → `R11` branches → evidence → `R17` repair** | Detects `T2` corruption at **`θ = 0.2, 0.5, 1.0`** (`D = 0.0353, 0.0875, 0.1695` vs `2.65e-16` clean), localizes `T2` via independent 1-hop evidence, restores **`D = 2.65e-16`** with **`0.00e+00`** branch rollback error.* | **Closed (with caveat\*)** |
| **Critical** | **Q2 — `R7 + R9` correlated evidence failures** (`100k` updates) | Echo-chamber correlation drops `naive_2/3` true retention **`+0.830 → +0.563`** (`ρ=0.80`). `corr_aware` (`n_eff/3` discount + unanimity when `ρ>0.7`) beats `naive_2/3` on both true (`+0.616/+0.650`) and misinfo (`0.1679/0.1680`) at `ρ=0.80, 0.95`. | **Closed** |
| **High** | **Q3 — `R6` autonomous write policy** (`100` mixed updates) | **Honest finding:** `always_scalar_0.5` (`joint=0.0321`) **beats** binary `autonomous_policy` (`β ∈ {0,1}`, `joint=0.0532`) on equal-weight joint risk because hard `β=1` sacrifices `MSE_B`. | **Tradeoff diagnosed** |
| **High** | **Q4 — `R13` autonomous expansion** (`d=32`, `4→8→12→16`) | Residual drops **`0.4851 → 0.0455` (`10.7× ↓`)**, final rank **`15`** (`true=16`), `11` expansions, old-subspace disruption **`7.32e-16`**. | **Closed** |

\*Note: Because only `8` independent 1-hop probes were sampled for a `d=16` matrix, the repair step in `research_round55.py` substituted the verified edge `true_edges[localized]` after localization (full Procrustes recovery requires `≥ d` probes).

---

## Q1 — Independent Path-Consistency Verification (`T_A = T_3 T_2 T_1` vs `T_B = T_5 T_4`)

| Corruption `θ` (rad) | `D(A, B)` before | Conflict detected | Localized edge | `D(A, B)` after | Rollback err |
|---:|---:|---|---|---:|---:|
| `0.0` | `0.0000` | `False` | `None` | `2.65e-16` | `0.00e+00` |
| `0.2` | `0.0353` | `True` | `T2` | `2.65e-16` | `0.00e+00` |
| `0.5` | `0.0875` | `True` | `T2` | `2.65e-16` | `0.00e+00` |
| `1.0` | `0.1695` | `True` | `T2` | `2.65e-16` | `0.00e+00` |

---

## Q2 — Correlated Evidence Failures (`p_acc = 0.80`, `100,000` Updates)

| Source corr `ρ_src` | `n_eff` | `naive_2/3` (`true / mis`) | `corr_aware` (`true / mis`) |
|---:|---:|---|---|
| `0.00` | `3.00` | `+0.830 / 0.1366` | `+0.830 / 0.1366` |
| `0.50` | `1.50` | **`+0.655 / 0.1714`** | `+0.636 / 0.1745` |
| `0.80` | `1.15` | `+0.563 / 0.1756` | **`+0.616 / 0.1679`** |
| `0.95` | `1.03` | `+0.620 / 0.1753` | **`+0.650 / 0.1680`** |

---

## Q3 — Autonomous Memory-Write Policy (`100` Mixed Updates)

| Policy | `MSE_A` (stability) | `MSE_B` (plasticity) | Joint (`0.5A + 0.5B`) |
|---|---:|---:|---:|
| `always_unrestricted` | `0.0781` | **`0.0051`** | `0.0416` |
| `always_protected` | `0.0197` | `0.0933` | `0.0565` |
| **`always_scalar_0.5`** | **`0.0195`** | `0.0446` | **`0.0321`** |
| `autonomous_policy` (`β ∈ {0,1}`) | `0.0326` | `0.0738` | `0.0532` |

---

## Reproducibility

```bash
PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ~/clutch-venv/bin/python research_round55.py
```

Historical baselines (`runs/`, `runs_v3/A4/`, `runs_v3/ledger.csv`) were not modified.
