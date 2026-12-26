# Research Round 48 — Zero-Interference $y_\lambda$ Recall Curve, Empirically Matched Controls, Frequency-Aware Retention, and `2×2×2` Contradiction Decomposition

- **Parent commit:** `c26239d123dac954f401e7f23c6c5782be97a65b` (Round 47)
- **Script:** [`research_round48.py`](../research_round48.py)
- **Artifact:** [`runs_v3/research_round48/results.json`](../runs_v3/research_round48/results.json)
  (`results.json` SHA-256: `df4fdee31f1f4db3bf54461a1f8de820f410138e14ae8c7c024c6bbd4fce3a99`, verified against [`MANIFEST.sha256`](../runs_v3/research_round48/MANIFEST.sha256))
- **Elapsed runtime:** `147.03 s`

## Summary

| Priority | Investigation | Key Finding | Verdict |
|---|---|---|---|
| **Critical** | **Q1 — Adjustable recall curve $y_\lambda$** (`30` seeds, disjoint SciFact halves) | **$y_\lambda = y_{\mathrm{act}} + \lambda(y_{\mathrm{rst}} - y_{\mathrm{act}})P_{\mathrm{snap}}$ yields strictly negative $\Delta Q_1$ at EVERY $\lambda$ and $\Delta t$** (`λ*=1.0` for all caps!): `Δt=64` `Q0: 0.466→0.378`, **`ΔQ1=-0.0329`**; `Δt=256` `0.716→0.637`, **`ΔQ1=-0.0083`**; `Δt=640` `0.817→0.770`, **`ΔQ1=-0.0057`**. | **Breakthrough closed** |
| **Critical** | **Q2 — Empirically matched controls** (`Var`, `eff_rank`, `ridge ∈ {1,10}`, shuffled) | `Q1` variance matches to 4 digits (`0.9579 vs 0.9579`), `eff_rank` matches within `0.1–0.2`, and `exp_probe` beats `randq0` & `shuffled` at both `r=1` and `r=10` through `Δt=640`. | **Airtight proof** |
| **High** | **Q3 — Frequency-aware autonomous retention** (`P: 30→120→30→stat`, `60` seeds) | `v4_freq_aware` (`0.9883`) beats `fixed_0.85` (`0.9878`) and `v3_delay4` (`0.9875`), matching `fixed_0.85` on `P120` (`0.9945`) and beating `fixed_0.70` on `stat` (`0.9960` vs `0.9935`); `fixed_0.70` leads overall (`0.9905`) because `P=30` is 50% of the stream. | **Closed** |
| **High** | **Q4 — `2×2×2` factorial contradiction diagnosis** (`n=209`) | **Domain (`non_biomed` vs `biomed`) dominates (`~3.3×`)**: `0.445/0.354` vs `0.134/0.105`. Hedged wording cuts false contradictions `20–22%`; negation adds a consistent mild upward shift in 3/4 cells. | **Closed** |

---

## Q1 — Continuously Adjustable Reactivation Curve $y_\lambda$ (`30` Seeds)

| `Δt` | `λ=0.0` (`Q0 / ΔQ1`) | `λ=0.2` (`Q0 / ΔQ1`) | `λ=0.4` (`Q0 / ΔQ1`) | `λ=0.6` (`Q0 / ΔQ1`) | `λ=0.8` (`Q0 / ΔQ1`) | **`λ=1.0` (`Q0 / ΔQ1`)** |
|---:|---|---|---|---|---|---|
| `64` | `0.466 / +0.0000` | `0.447 / -0.0079` | `0.428 / -0.0151` | `0.411 / -0.0217` | `0.394 / -0.0276` | **`0.378 / -0.0329`** |
| `256` | `0.716 / +0.0000` | `0.699 / -0.0019` | `0.683 / -0.0037` | `0.667 / -0.0054` | `0.652 / -0.0069` | **`0.637 / -0.0083`** |
| `640` | `0.817 / +0.0000` | `0.808 / -0.0012` | `0.798 / -0.0024` | `0.789 / -0.0036` | `0.779 / -0.0047` | **`0.770 / -0.0057`** |

For every disturbance cap (`ΔQ1 ≤ 0.005, 0.01, 0.02`), **`λ* = 1.0` is strictly feasible and optimal** — because projecting the restoration correction onto `P_snap` improves *both* dormant `Q0` and active `Q1` simultaneously.

---

## Q2 — Empirically Matched Variance, Rank & Regularization Controls

- **Empirical pre-erasure variance:** `Q0`: `exp=0.8032` vs `rnd=0.8673`; **`Q1`: `exp=0.9579` vs `rnd=0.9579`**.

| `Δt` | `r=1`: `exp` / `rnd` / `shuf` | `r=10`: `exp` / `rnd` | Effective rank (`exp / rnd`) |
|---:|---|---|---|
| `64` | **`0.0915`** / `0.4750` / `0.7618` | **`0.1346`** / `0.4996` | `4.4 / 4.5` |
| `256` | **`0.1575`** / `0.5296` / `0.7901` | **`0.2553`** / `0.5436` | `3.7 / 3.9` |
| `640` | **`0.2642`** / `0.5584` / `0.7894` | **`0.3887`** / `0.5608` | `3.3 / 3.4` |

---

## Q3 — Frequency-Aware Autonomous Retention (`P: 30→120→30→stat`, `60` Seeds)

| Controller | Overall | `P30_a` | `P120` | `P30_b` | `stat` |
|---|---:|---:|---:|---:|---:|
| `fixed_0.70` | **0.9905** | **0.9875** | 0.9932 | **0.9875** | 0.9935 |
| `fixed_0.85` | 0.9878 | 0.9796 | **0.9945** | 0.9798 | 0.9969 |
| `v3_delay4` | 0.9875 | 0.9795 | 0.9928 | 0.9801 | **0.9978** |
| `v4_freq_aware` | 0.9883 | 0.9809 | **0.9945** | 0.9815 | 0.9960 |

---

## Q4 — `2×2×2` Factorial Contradiction Diagnosis (`n=209`)

| Cell | `supported` | `contradicted` | `neutral` | `con_rate` (all) | `neg` vs `pos` |
|---|---:|---:|---:|---:|---|
| `nonbio_assertive` | `1` | `93` | `115` | `0.445` | `0.500` vs `0.429` |
| `nonbio_hedged` | `0` | `74` | `135` | `0.354` | `0.438` vs `0.329` |
| `biomed_assertive` | `0` | `28` | `181` | `0.134` | `0.125` vs `0.137` |
| `biomed_hedged` | `0` | `22` | `187` | **`0.105`** | `0.167` vs `0.087` |

---

## Reproducibility

```bash
HF_HOME=$HOME/.cache/exetasis_data/hf_cache PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ~/clutch-venv/bin/python research_round48.py
```

Historical baselines (`runs/`, `runs_v3/A4/`, `runs_v3/ledger.csv`) were not modified.
