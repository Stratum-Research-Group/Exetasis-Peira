# Research Round 57 — 3-Way Repair Gate (`90/90`), Boiling-Frog Drift Protection, Unequal-Overlap Attractors, and Archive-Backed Recovery

- **Parent commit:** `cb119e2f964704bee76a4362e4b13c2bf8c7804a` (Round 56)
- **Script:** [`research_round57.py`](../research_round57.py)
- **Artifact:** [`runs_v3/research_round57/results.json`](../runs_v3/research_round57/results.json)
  (`results.json` SHA-256: `6f953047990eaea73a04411d6f7df06aa98997411288ee718913cc418906a1b9`, verified against [`MANIFEST.sha256`](../runs_v3/research_round57/MANIFEST.sha256))
- **Elapsed runtime:** `0.66 s`

## Summary

| Priority | Investigation | Key Finding | Verdict |
|---|---|---|---|
| **Critical** | **Q1 — Autonomous 3-way repair gate** (`90` trials) | **`90/90` (`1.000`)**: `genuine → 30 REPAIR`, `adversarial → 30 REJECT`, `undersampled → 30 ABSTAIN`. | **Closed** |
| **Critical** | **Q2 — Boiling-frog cumulative drift** (`80k` updates, `dot=0.25`) | `halfspace_lock` drifts to **`+0.2500`**; **`angular_trust_region(0.85)`** holds **`+1.0000`**. | **Closed** |
| **High** | **Q3 — Unequal-overlap attractors** (`4` orth + `2` twins, `ρ_pair ≤ 0.9`) | **`isolated_4 = 1.000`** and **`twin_pair_2 = 1.000`** across all `ρ_pair ∈ [0.0, 0.9]` (unlike 6-way global overlap collapse at `ρ=0.8` in R56). | **Closed** |
| **High** | **Q4 — Evicted knowledge recovery** (`r_max=12`, returning subspace) | `archive_backed` cuts overall residual **`0.5000 → 0.0373 → 0.0286`** and return-phase residual **`0.0702 → 0.0354` (`1.98× ↓`)** using only **`512 B`** of FP16 archive. | **Closed** |

---

## Q1 — Autonomous 3-Way Repair Acceptance Gate (`90` Trials, `d = 16`)

| Ground truth \ Decision | `REPAIR` | `REJECT` | `ABSTAIN` |
|---|---:|---:|---:|
| `genuine` (`30`) | **`30`** | `0` | `0` |
| `adversarial` (`30`) | `0` | **`30`** | `0` |
| `undersampled` (`30`) | `0` | `0` | **`30`** |

---

## Q2 — Cumulative Boiling-Frog Drift Protection (`80,000` Permissible Updates, `cos(y, anchor) = 0.25`)

- `halfspace_lock` (`dot ≥ 0`): **`+0.2500`** (drifted to attacker direction)
- **`angular_trust_region` (`cos ≥ 0.85`):** **`+1.0000`** (zero cumulative drift)

---

## Q3 — Unequal Overlap (`4` Orthogonal + `2` Twins, `corr = 0.35`, `60` Trials/Level)

- At every `ρ_pair ∈ {0.0, 0.3, 0.6, 0.8, 0.9}`: **`isolated_4 = 1.000`** and **`twin_pair_2 = 1.000`**.

---

## Q4 — Recovery of Evicted Historical Knowledge (`r_max = 12`, Returning Subspace)

| Method | Overall residual | Return phase (`600–800`) | Extra FP16 archive |
|---|---:|---:|---:|
| `fixed_r12` | `0.5000` | `0.0000` | `0 B` |
| `evict_only` | `0.0373` | `0.0702` | `0 B` |
| **`archive_backed`** | **`0.0286`** | **`0.0354`** (`1.98× ↓`) | **`512 B`** |

---

## Reproducibility

```bash
PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ~/clutch-venv/bin/python research_round57.py
```

Historical baselines (`runs/`, `runs_v3/A4/`, `runs_v3/ledger.csv`) were not modified.
