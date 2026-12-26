# Research Round 47 — Interference-Free Selective Reactivation, Matched-Variance Proof, Periodic Lag Diagnosis, and Root Cause of False Contradictions

- **Parent commit:** `aa5487a1c129a280171a7e2d712d262b04ba5129` (Round 46)
- **Script:** [`research_round47.py`](../research_round47.py)
- **Artifact:** [`runs_v3/research_round47/results.json`](../runs_v3/research_round47/results.json)
  (`results.json` SHA-256: `1a9ccc01df5f848e8fca3c0f4075031307cf72a16f5d557c07a1a67463c825a5`, verified against [`MANIFEST.sha256`](../runs_v3/research_round47/MANIFEST.sha256))
- **Elapsed runtime:** `219.55 s`

## Summary

| Priority | Investigation | Key Finding | Verdict |
|---|---|---|---|
| **Critical** | **Q1 — Interference-free selective reactivation** (`Pa1 = I - Pa0_snap`, `30` seeds) | Eliminates **`88%–100%` of the Round 46 `Q1_static` spillover** (`Δt=640`: `0.2990 → 0.1189`, **`-0.1800` vs naive**; `Δt=64`: `0.1329`, **better than `active=0.1569`**) while recovering suppressed `Q0` (`-0.088` to `-0.122`). | **Closed** |
| **Critical** | **Q2 — Matched-variance random-`Q0` control** (`30` seeds, disjoint SciFact halves) | `exp_probe` beats **matched-variance random-`Q0` control** by **`2.1×–7.4×`** across `Δt = 8..640` (`Δt=640`: `0.2859` vs `0.5875` vs `erased=0.5960`). Rules out duration, LR, warmup, **and** general `Q0` variance. | **Proven** |
| **High** | **Q3 — Periodic-motion adaptation lag** (`P ∈ {30, 60, 120}`, `60` seeds) | `v3_fast_periodic` cuts phase lag **`3.1→2.0`** (`P=30`), **`3.9→2.1`** (`P=60`), and **`5.8→3.3`** (`P=120`), lifting `P=30` overlap `0.9797 → 0.9845`. | **Closed** |
| **High** | **Q4 — Causes of false contradictions** (`4` conditions, `n=209`) | **`generic_neutral` triggers `93/209 (44.5%)` false contradictions** — **`4×` higher** than `unrelated_scifact` (`11.0%`) / `lex_matched_unrelated` (`10.0%`) and **`10×` higher** than `empty_evidence` (`4.3%`). Root cause: **topic/domain mismatch + mild negation prior**. | **Closed** |

---

## Q1 — Interference-Free Selective Reactivation (`Pa1 = I - Pa0_snap`, `30` Seeds)

| `Δt` | `Q0`: `act` / `naive` / **`orth`** | `Q1_static`: `act` / `naive` / **`orth`** | `orth − naive` (`Q1`) |
|---:|---|---|---:|
| `8` | `0.1625` / `0.1420` / **`0.1420`** | `0.1220` / `0.1125` / **`0.1125`** | `-0.0000` |
| `64` | `0.5407` / `0.3395` / **`0.4234`** | `0.1569` / `0.2429` / **`0.1329`** | **`-0.1099`** |
| `256` | `0.7863` / `0.4916` / **`0.6640`** | `0.1139` / `0.2948` / **`0.1349`** | **`-0.1599`** |
| `640` | `0.8820` / `0.6169` / **`0.7938`** | `0.1017` / `0.2990` / **`0.1189`** | **`-0.1800`** |

---

## Q2 — Matched-Variance Random-`Q0` Control (`30` Seeds, Disjoint SciFact Halves)

`Ms_randQ0` receives **identical `Q1` targets, identical `Q0` target variance, identical `T1 + Δt` steps, and identical `η_d` / CUSUM schedule**, differing only in using an independent random mapping inside `Q0` before `T1`.

| `Δt` | `exp_probe` | `randq0_var_probe` | `erased_ctrl_probe` | Ratio (`randVar / exp`) |
|---:|---:|---:|---:|---:|
| `8` | **0.0661** | `0.4875` | `0.5844` | **`7.4×`** |
| `64` | **0.0957** | `0.5210` | `0.5873` | **`5.4×`** |
| `256` | **0.1678** | `0.5593` | `0.5892` | **`3.3×`** |
| `640` | **0.2859** | `0.5875` | `0.5960` | **`2.1×`** |

---

## Q3 — Periodic-Motion Adaptation Lag (`P ∈ {30, 60, 120}`, `60` Seeds)

| Period `P` | `fixed_0.70` (ov / lag) | `fixed_0.85` (ov / lag) | `v3_delay4` (ov / lag) | **`v3_fast_periodic` (ov / lag)** |
|---:|---|---|---|---|
| `30` | **`0.9875` / `2.0`** | `0.9795` / `4.0` | `0.9797` / `3.1` | `0.9845` / **`2.0`** |
| `60` | **`0.9918` / `2.0`** | `0.9888` / `5.0` | `0.9891` / `3.9` | `0.9901` / **`2.1`** |
| `120` | `0.9933` / `2.2` | **`0.9944`** / `5.3` | `0.9928` / `5.8` | `0.9931` / `3.3` |

---

## Q4 — Causes of False Scientific Contradictions (`n=209` AI2 SciFact Dev)

| Evidence condition | `supported` | `contradicted` | `neutral` | `con_rate` (all) | `neg` vs `pos` claims |
|---|---:|---:|---:|---:|---|
| `empty_evidence` | `4` | `9` | `196` | `0.043` | `0.104` vs `0.025` |
| **`generic_neutral`** | `1` | **`93`** | `115` | **`0.445`** | `0.500` vs `0.429` |
| `unrelated_scifact` | `0` | `23` | `186` | `0.110` | `0.167` vs `0.093` |
| `lex_matched_unrelated` | `1` | `21` | `187` | `0.100` | `0.125` vs `0.093` |

---

## Reproducibility

```bash
HF_HOME=$HOME/.cache/exetasis_data/hf_cache PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ~/clutch-venv/bin/python research_round47.py
```

Historical baselines (`runs/`, `runs_v3/A4/`, `runs_v3/ledger.csv`) were not modified.
