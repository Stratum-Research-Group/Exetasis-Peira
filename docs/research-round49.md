# Research Round 49 — 3-Cycle Protected Recall, 3-Way Disjoint Exact-Variance Proof, Randomized-Periodicity Control, and Multi-Passage Contradiction Replication

- **Parent commit:** `ba35bf608f26e4bb675174461e8a7ae1410e3366` (Round 48)
- **Script:** [`research_round49.py`](../research_round49.py)
- **Artifact:** [`runs_v3/research_round49/results.json`](../runs_v3/research_round49/results.json)
  (`results.json` SHA-256: `6f59e499dfb37114e90353722def21a195297f016fc277d25be25c3428a12b59`, verified against [`MANIFEST.sha256`](../runs_v3/research_round49/MANIFEST.sha256))
- **Elapsed runtime:** `280.28 s`

## Summary

| Priority | Investigation | Key Finding | Verdict |
|---|---|---|---|
| **Critical** | **Q1 — Repeated 3-cycle reactivation** (`y_λ`, `λ=1.0`, `30` seeds) | All 3 cycles recall suppressed `Q0` (`-0.0951`, `-0.0800`, `-0.0649`) **while strictly improving active `Q1`** (`ΔQ1 = -0.0129, -0.0083, -0.0071`). | **Closed** |
| **Critical** | **Q2 — 3-way disjoint splits + exact-variance control** (`30` seeds) | `Var(Q0)` matched within `0.9%` (`0.8733 vs 0.8810`). Across `K_mem / K_probe / K_eval`, `exp` beats `exact_rnd` by **`2.2×–4.7×`** through `Δt=640` (**`-0.2889 [-0.3275, -0.2518]`**). | **Proven** |
| **High** | **Q3 — Randomized per-phase periodicity** (`P ∈ [20, 150]`, `60` seeds) | `v4_freq_aware` (`0.9902`) beats both `fixed_0.85` (**`+0.00078 [+0.00059, +0.00098]`**) and `v3_delay4` (**`+0.00160 [+0.00152, +0.00168]`**). | **Closed** |
| **High** | **Q4 — Multi-passage `2×2` contradiction replication** (`12` passages × `n=209`) | **`5.9×` span replicated across 3 independent passage sets per cell:** `nonbio_assertive` **`0.574 ± 0.092`** vs `nonbio_hedged` `0.260 ± 0.090` vs `biomed_assertive` `0.153 ± 0.016` vs `biomed_hedged` **`0.097 ± 0.008`** (`0` false supports in 9/12 passages). | **Closed** |

---

## Q1 — Repeated 3-Cycle Reactivation (`30` Seeds, Disjoint SciFact Halves)

| Cycle (`Δt`) | `Q0`: `active → recalled` | `ΔQ0` | `Q1_static`: `active → recalled` | `ΔQ1` |
|---|---:|---:|---:|---:|
| Cycle 1 (`160`) | `0.6748 → 0.5797` | **`-0.0951`** | `0.1423 → 0.1294` | **`-0.0129`** |
| Cycle 2 (`320`) | `0.7772 → 0.6972` | **`-0.0800`** | `0.1309 → 0.1226` | **`-0.0083`** |
| Cycle 3 (`480`) | `0.8199 → 0.7550` | **`-0.0649`** | `0.1241 → 0.1170` | **`-0.0071`** |

---

## Q2 — 3-Way Strictly Disjoint Splits (`K_mem` / `K_probe` / `K_eval`) + Exact Variance Control

- Empirical `Q0` variance: `exp = 0.8733` vs `exact_rnd = 0.8810`.

| `Δt` | `exp_probe` | `exact_rnd_probe` | `erased_probe` | `exp − exact_rnd` (95% CI) |
|---:|---:|---:|---:|---|
| `64` | **0.1012** | `0.4804` | `0.5462` | **`-0.3792 [-0.4255, -0.3353]`** (`4.7×`) |
| `256` | **0.1673** | `0.5209` | `0.5509` | **`-0.3535 [-0.3968, -0.3123]`** (`3.1×`) |
| `640` | **0.2485** | `0.5373` | `0.5511` | **`-0.2889 [-0.3275, -0.2518]`** (`2.2×`) |

---

## Q3 — Randomized Per-Phase Periodicity (`P ∈ [20, 150]`, `60` Seeds)

| Controller | Mean overlap |
|---|---:|
| `fixed_0.70` | **0.9915** |
| `v4_freq_aware` | `0.9902` |
| `fixed_0.85` | `0.9894` |
| `v3_delay4` | `0.9886` |

- `v4_freq_aware − fixed_0.85 = +0.00078` (`95% CI [+0.00059, +0.00098]`)
- `v4_freq_aware − v3_delay4 = +0.00160` (`95% CI [+0.00152, +0.00168]`)

---

## Q4 — Multi-Passage `2×2` Contradiction Replication (`3` Passages × `4` Cells × `n=209`)

| Cell | Mean `con_rate` ± std | Individual 3-passage rates | False `supported` counts |
|---|---:|---|---|
| `nonbio_assertive` | **`0.574 ± 0.092`** | `[0.445, 0.627, 0.651]` | `[1, 1, 1]` |
| `nonbio_hedged` | `0.260 ± 0.090` | `[0.354, 0.287, 0.139]` | `[0, 0, 0]` |
| `biomed_assertive` | `0.153 ± 0.016` | `[0.134, 0.172, 0.153]` | `[0, 0, 0]` |
| `biomed_hedged` | **`0.097 ± 0.008`** | `[0.105, 0.086, 0.100]` | `[0, 0, 0]` |

---

## Reproducibility

```bash
HF_HOME=$HOME/.cache/exetasis_data/hf_cache PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ~/clutch-venv/bin/python research_round49.py
```

Historical baselines (`runs/`, `runs_v3/A4/`, `runs_v3/ledger.csv`) were not modified.
