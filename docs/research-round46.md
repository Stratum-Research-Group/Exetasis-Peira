# Research Round 46 — Matched-Duration Dormant-Memory Proof, Selective Reactivation Spillover, False-Contradiction Bias, 10-Seed Checkpointing, and `T=2,400` `v3_delay4`

- **Parent commit:** `9adfd169ec6a85e4daa5d6834e148dafa0edfdf9` (Round 45)
- **Script:** [`research_round46.py`](../research_round46.py)
- **Artifact:** [`runs_v3/research_round46/results.json`](../runs_v3/research_round46/results.json)
  (`results.json` SHA-256: `92776d4f6e79aea4abe3391fb4e5481f8a2d46db090db6f820446156e7889255`, verified against [`MANIFEST.sha256`](../runs_v3/research_round46/MANIFEST.sha256))
- **Elapsed runtime:** `228.85 s`

## Summary

| Priority | Investigation | Key Finding | Verdict |
|---|---|---|---|
| **Critical** | **Q1–Q3 — Matched-duration, matched-rule control + selective zero-supervision `Q0` reactivation** (`30` seeds, disjoint SciFact halves) | Exposed-model probe beats **matched-duration** control by **`2.0×–8.8×`** (`Δt=640`: `0.3138` vs `0.6169`, `-0.3032`). Zero-supervision selective `Q0` restore recovers `-0.21` to `-0.28` MSE, **but** leaks **`+0.08`–`+0.19` spillover onto `Q1_static`** for `Δt ≥ 64` (because `Pa0_snap + Pa1_cur ≠ I`). | **Dormant memory proven; spillover mechanism diagnosed** |
| **High** | **Q4 — Persistent false contradictions** (`3` unrelated offsets) | `0/209` (`0.0%`) false `supported` at **all 3 offsets**; `22–33/209` (`10.5%–15.8%`) false `contradicted`. Negation/decrease markers are higher in false contradictions (`31.8%` vs `21.9%`). | **Diagnosed (asymmetric NLI bias)** |
| **High** | **Q5 — Complete-trajectory `max_seg_err` (`10` randomized `12×`-burst seeds)** | Across 10 seeds, **fixed equal-stride beats adaptive on median `max_seg_err`** at all 3 budgets (`K=4`: `2/10` adapt wins; `K=8`: `4/10`; `K=16`: `5/10`). | **Honest negative (overturns single-seed R45 impression)** |
| **High** | **Q6 — Long 7-regime nonstationary stream** (`T=2,400`, `60` seeds) | **`v3_delay4` (`0.9885`)** beats both `fixed_0.85` (**`+0.00288 [+0.00256, +0.00319]`**) and `v4_hyst_fixed` (**`+0.00009 [+0.00003, +0.00015]`**). | **Closed** |

---

## Q1–Q3 — Matched-Duration Control & Zero-Supervision Selective Reactivation (`30` Seeds)

Both `Ms_exp` and `Ms_ctl` ran for the **exact same `T1 + Δt` steps**, with identical `η_d = Df / (Df + t)` and `Tw = 400` CUSUM warmup. `Ms_ctl` saw the erased target `base - (base @ P0)` for all `t ∈ [1, T1 + Δt]`.

| `Δt` | `exp_probe` | `MATCHED_ctrl_probe` | `exp − ctrl` | Selective `Q0` (`act → sel`) | `Q1_static` (`act → sel`) |
|---:|---:|---:|---:|---|---|
| `8` | **0.0686** | 0.6011 | **`-0.5325`** (`8.8×`) | `0.1728 → 0.1481` (`-0.0247`) | `0.1190 → 0.1092` (`-0.0098`) |
| `64` | **0.1072** | 0.6091 | **`-0.5020`** (`5.7×`) | `0.6180 → 0.4076` (**`-0.2104`**) | `0.1507 → 0.2334` (`+0.0828`) |
| `256` | **0.1988** | 0.6028 | **`-0.4039`** (`3.0×`) | `0.8721 → 0.5904` (**`-0.2818`**) | `0.1126 → 0.2826` (`+0.1699`) |
| `640` | **0.3138** | 0.6169 | **`-0.3032`** (`2.0×`) | `0.9841 → 0.7229` (**`-0.2612`**) | `0.1004 → 0.2932` (`+0.1928`) |

**Key takeaway:** Dormant `Q0` knowledge is unequivocally real (`2.0×–8.8×` vs a matched-duration, matched-rule control on disjoint documents). Zero-supervision router reactivation recovers `0.21–0.28` MSE on `Q0`, and the spillover onto `Q1_static` at `Δt ≥ 64` identifies the exact geometric requirement for clean reactivation: `Pa0_restored + Pa1_current` must remain orthogonal (`I = P0 + P1`).

---

## Q4 — Persistent False Contradictions Across 3 Unrelated Offsets

| Unrelated offset | `supported` | `contradicted` | `neutral` |
|---|---:|---:|---:|
| `+500` | **`0`** | `22` (`10.5%`) | `187` (`89.5%`) |
| `+1000` | **`0`** | `33` (`15.8%`) | `176` (`84.2%`) |
| `+1500` | **`0`** | `23` (`11.0%`) | `186` (`89.0%`) |

- Negation/decrease marker rate in R45 false contradictions: **`7/22 (31.8%)`** vs **`41/187 (21.9%)`** in all other claims (`+9.9 pp`).

---

## Q5 — Complete-Trajectory `max_seg_err` (`10` Randomized `12×`-Burst Seeds, `H=16,384`)

| `K` | `fixed` med `max_seg` | `adaptive` med `max_seg` | Adaptive wins | `fixed` med `z0` | `adaptive` med `z0` |
|---:|---:|---:|---:|---:|---:|
| `4` | **`4.602e-12`** | `6.136e-12` | `2/10` | **`6.015e-14`** | `7.381e-14` |
| `8` | **`2.533e-12`** | `3.026e-12` | `4/10` | **`4.132e-14`** | `8.094e-14` |
| `16` | **`7.962e-13`** | `1.261e-12` | `5/10` | **`1.039e-14`** | `1.638e-14` |

Multi-seed evaluation confirms **fixed equal-stride checkpointing** as the simpler and stronger default on this problem family.

---

## Q6 — Long 7-Regime Nonstationary Stream (`T=2,400`, `60` Seeds)

| Controller | Mean overlap |
|---|---:|
| `fixed_0.85` | `0.9856` |
| `v3_delay3` | `0.9871` |
| **`v3_delay4`** | **`0.9885`** |
| `v4_hyst_fixed` | `0.9884` |

- `v3_delay4 − fixed_0.85 = +0.00288` (`95% CI [+0.00256, +0.00319]`)
- `v3_delay4 − v4_hyst_fixed = +0.00009` (`95% CI [+0.00003, +0.00015]`)

---

## Reproducibility

```bash
HF_HOME=$HOME/.cache/exetasis_data/hf_cache PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ~/clutch-venv/bin/python research_round46.py
```

Historical baselines (`runs/`, `runs_v3/A4/`, `runs_v3/ledger.csv`) were not modified.
