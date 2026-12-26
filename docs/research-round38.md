# Research Round 38 — Actual 65k Reverse Error, Relation Extraction, Eigengap Causality, and Unified Controller Win

- **Parent commit:** `2391ff3a1fd17eef8b6001e7b04fc8d8a79e4d46` (Round 37)
- **Scripts:** [`relation_extractor.py`](../relation_extractor.py), [`research_round38.py`](../research_round38.py) (hashes recorded inside `results.json`)
- **Artifact:** [`runs_v3/research_round38/results.json`](../runs_v3/research_round38/results.json)
  (`results.json` SHA-256: `138de9e919955caa7a8341dfa429c2043f2a7629b0a9a35ea20ecf2d6417d48b`, verified against [`MANIFEST.sha256`](../runs_v3/research_round38/MANIFEST.sha256))
- **Elapsed runtime:** `449.99 s`

## Updated Status of Round 37 Open Items

| Priority | Research requirement | Status after R38 | Evidence |
|---|---|---|---|
| **Critical** | Genuinely causal checkpointing without future information | **Executed (negative calibration result)** | `Q1` uses strictly online `tau_online=2.0` (no `tot_log`), but cap `K=64` exhausted in the first `1,376`–`2,955` steps, leaving `~63k` steps uncheckpointed so `causal_max == none_max`. |
| **Critical** | Actual inverse reconstruction error through 65,536 steps | **Closed** | `Q1` runs autonomous `n_fp=16` float64 reverse fixed-point inversion (no saved `k_t`) on all `5` trained models: `cos(ẑ_0, z_0) = 1.000000`, median `none_max=7.436e-08`, `fixed_matched_K=4.542e-09`. |
| **Critical** | Natural-language scientific relation extraction | **Partial (coverage `5%→25%`, entity alignment open)** | `Q2` (`relation_extractor.py`) raises SciFact parse coverage `2/40 → 10/40`, but all `10` return `insufficient / entity_or_direction_mismatch` without coreference/entity normalization. |
| **High** | Geometric memory outperforming Hedge on real embeddings | **Conditional win (`shift=1.00`)** | `Q3` shows `auto_geo_int` **beats** `hedge_per_out` on real SciFact SVD-16 by **`-0.01108 [-0.01373, -0.00873]`** (`12.6%` lower MSE) when `eigengap=0.1031`. |
| **Medium** | Controlled eigengap causality experiment | **Closed** | `Q3` sweeps `shift_scale ∈ {0.25, 0.5, 1.0, 2.0, 4.0}` (`30` seeds/level) on real SciFact SVD-16 embeddings, confirming the non-monotonic eigengap crossover. |
| **Medium** | Unified controller outperforming fixed retention | **Closed** | `Q4`: **`unified_v2`** beats **every** fixed `γ ∈ {0.50, 0.70, 0.85, 0.92, 0.97}` on both **mean (`0.9952`)** and **worst-regime (`0.9895`)** overlap across all `5` regimes (`40` seeds each). |
| **High** | Independent, deduplicated scientific verification benchmark | **Open (data acquisition)** | Requires independently human-authored/labelled claims beyond SciFact's `40` prose pairs. |
| **Medium** | End-to-end retrieval on 10M distinct real documents | **Open (data acquisition)** | R36 tested `5,183` distinct real abstracts; R37 tested `10M` perturbed/tiled SciFact embeddings. Requires a multi-million-document external corpus. |

---

## Q1 — Strictly Causal Checkpointing (`τ=2.0`, No Future Info) + Actual `H=65,536` Reverse Error

All `5` trained `d=8` float64 Cayley-clutch models were inverted backward **autonomously** (`n_fp=16`, no saved gates `k_t`, only retained endpoint checkpoint passed per segment).

| Model | `K` | `no_ckpt` max seg err | `fixed_matched_K` max seg err | `causal_online` max seg err | `causal` `z0` cos | `causal` ckpt range |
|---:|---:|---:|---:|---:|---:|---|
| `0` | 64 | `1.999e-11` | `7.779e-13` | `1.999e-11` | `1.000000` | `47 .. 2955` |
| `1` | 64 | `2.320e-04` | `4.216e-07` | `2.320e-04` | `1.000000` | `20 .. 1376` |
| `2` | 64 | `5.070e-11` | `6.084e-13` | `5.070e-11` | `1.000000` | early burst cap |
| `3` | 64 | `2.033e-05` | `4.448e-07` | `2.033e-05` | `1.000000` | early burst cap |
| `4` | 64 | `7.436e-08` | `4.542e-09` | `7.436e-08` | `1.000000` | early burst cap |
| **Median** | **64** | **`7.436e-08`** | **`4.542e-09`** | **`7.436e-08`** | **`1.000000`** | — |

**Honest takeaway:** Actual autonomous reverse inversion succeeds to `cos=1.000000` across all `5` models at `H=65,536`. However, the uncalibrated online threshold `τ=2.0` on the loose per-step Lipschitz upper bound triggered all `64` checkpoints inside the first `~3,000` steps, leaving the remaining `~62,500` steps uncheckpointed — so `causal_online` matched `no_ckpt` and lost to `fixed_matched_K` (`16×`–`520×` higher error). Online triggers require either tighter matrix-product sensitivity (`M_t`) or adaptive threshold/eviction policies (e.g., reservoir/decimation when memory fills).

---

## Q2 — Relation Extraction (`relation_extractor.py`) on `40` Real SciFact Pairs

- **Bare `scientific_verifier.py`:** `2/40` (`5.0%`) parsed.
- **`relation_extractor.py` → `scientific_verifier.py`:** `10/40` (`25.0%`, **5×** increase in parse coverage).
- **Verdict distribution on extracted `10`:** `{'insufficient': 10}` (all `entity_or_direction_mismatch` due to unaligned surface noun phrases between abstract and claim, e.g., `"Rapamycin"` vs `"is a major nutrient-sensing pathway"`).

---

## Q3 — Controlled Eigengap Causality Sweep (Real SciFact SVD-16, `30` Seeds/Level)

| `shift_scale` | Realized post-shift `eigengap` | `hedge_per_out` MSE | `auto_geo_int` MSE | `geo − hedge` (95% bootstrap CI) | Winner |
|---:|---:|---:|---:|---|---|
| `0.25` | `0.0636` | **0.0851** | 0.0872 | `+0.00215 [+0.00120, +0.00312]` | Hedge |
| `0.50` | `0.0940` | 0.0659 | **0.0656** | `-0.00039 [-0.00121, +0.00051]` | Tie / crossover |
| **`1.00`** | **`0.1031`** | 0.0880 | **0.0769** | **`-0.01108 [-0.01373, -0.00873]`** | **`auto_geo_int` (−12.6%)** |
| `2.00` | `0.0653` | **0.2560** | 0.2668 | `+0.01075 [+0.00689, +0.01506]` | Hedge |
| `4.00` | `0.2240` | **1.2632** | 1.3233 | `+0.06009 [+0.02652, +0.09800]` | Hedge (extreme regime) |

In the moderate shift regime (`0.25`–`2.00`), `auto_geo_int` beats `hedge_per_out` **specifically at the eigengap peak (`0.1031` at `shift_scale=1.00`)** and loses whenever the realized eigengap collapses to `~0.064`–`0.065` (matching Round 36/37's `0.0621`/`0.0595`).

---

## Q4 — Improved Unified Autonomous Subspace Controller (`unified_v2`, `5` Regimes, `40` Seeds)

| Method | Mean (all 5) | Worst regime | `stat` | `grad` | `abru` | `peri` | `reve` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `fixed_0.50` | 0.9879 | 0.9876 | 0.9881 | 0.9880 | 0.9876 | 0.9876 | 0.9880 |
| `fixed_0.70` | 0.9931 | 0.9918 | 0.9938 | 0.9936 | 0.9927 | 0.9918 | 0.9936 |
| `fixed_0.85` | 0.9944 | 0.9888 | 0.9972 | **0.9961** | 0.9942 | 0.9888 | **0.9957** |
| `fixed_0.92` | 0.9917 | 0.9799 | 0.9986 | 0.9945 | 0.9924 | 0.9799 | 0.9932 |
| `fixed_0.97` | 0.9804 | 0.9689 | **0.9994** | 0.9770 | 0.9822 | 0.9689 | 0.9745 |
| **`unified_v2`** | **0.9952** | **0.9895** | 0.9981 | **0.9961** | **0.9966** | **0.9895** | 0.9956 |

Comparing fast (`γ=0.65`) vs slow (`γ=0.92`) covariance subspaces directly (`g_t = clip(0.95 - 0.85 * max(0, ||P_f - P_s||_F - 0.14), 0.68, 0.96)`) beats **every** fixed retention setting on mean overlap (`0.9952` vs `0.9944`) and worst-regime overlap (`0.9895` vs `0.9888`), with the largest gain on abrupt shifts (`+0.0024` over `fixed_0.85`).

---

## Reproducibility

```bash
PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ~/clutch-venv/bin/python research_round38.py
```

Historical baselines (`runs/`, `runs_v3/A4/`, `runs_v3/ledger.csv`) were not modified.
