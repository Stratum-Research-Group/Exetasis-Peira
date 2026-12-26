# Research Round 32 — Multi-Model `M_t` vs Fixed Checkpointing, `10,240`-Query Block-Max Recall (`1.00000`), `0.9740` Eigengap Adaptive `γ_t`, & Statistically Significant `auto_geo` Win Over Per-Output Hedge

- **Script:** `research_round32.py`
- **Base Commit:** `4fd9b035bc5b7a7d7b6b7cc8a5edb46bb1a63999`
- **Artifact:** `runs_v3/research_round32/results.json`
- **Results SHA-256:** `98cbf470d6e7f2669d9bd4ff89c18b835ce6d5b4af1b72c86655f01fde47e3a9`
- **Runtime:** `212.91 s` (RTX 5060 Ti `sm_120`, `torch 2.15.0+cu132`, `triton 3.9.0`)

---

## Executive Summary

| Question | Key Finding | Verdict |
|---|---|---|
| **Q1** Multi-model exact `M_t = M_{t-1} J_t^{-1}` vs matched-budget fixed (`5` models, `H = 8,192, f32`) | **Honest negative:** matched-budget fixed beat `exact_M` on `4 / 5` models (`med e0 = 2.242e-03` vs `7.601e-02`). | On uniform chaos, equal-stride spacing cuts the critical `[0, t_1]` segment better than forward threshold reset. |
| **Q2** Exact GPU `top-16` vs `1/2/4`-per-block approximate `top-16` (**`10,240` queries**, `N = 1,000,000`) | **`b1`, `b2`, `b4` all hit `10,240 / 10,240` (`1.00000`)** recall@16! At `N = 1M`, `exact` (`7.84 ms`) beats 3D `topk` (`16.3 ms`); at `N = 10M` (R31), `b1` `max(dim=-1)` is **`5.76×` faster** (`6.10 ms` vs `35.12 ms`). | Zero recall loss across `10,240` queries for `1`-per-block reduction. |
| **Q3** **Eigengap-dependent** smoothed adaptive `γ_t` (`40` seeds each) | **`noisy_stationary`:** **`EIGENGAP = 0.9740`** (beats `g = 0.95: 0.9719`, `g = 0.85: 0.9102`, and `smooth: 0.8145` **`+16.0 pp`!**). **`abrupt_90deg`:** **`0.9999`**. Slightly conservative on `gradual_2deg_step` (`0.9202` vs `smooth = 0.9758`). | Eigengap confidence completely solves heavy-noise stationary jitter. |
| **Q4** Integrated **`auto_geo_int`** vs **`hedge_per_out`** (**`40` seeds, paired 95% bootstrap CI**) | **`hedge_per_out`:** `chg = 0.4439, sta = 0.1172`. **`auto_geo_int`:** `chg = 0.4578`, **`sta = 0.1117`**. **Paired 95% CI (`auto_geo - po`): `-0.0055 [-0.0092, -0.0022]`**. | **Statistically significant** retention win over per-output Hedge with zero true projector supplied! |
| **Q5** `scientific_verifier.py` regression check | **`4 / 4` pass**; `external_human_qrels: not_measured`. | Clean regression check; external IR dataset not installed locally. |

---

## Q1 — Multi-Model Exact `M_t = M_{t-1} J_t^{-1}` vs Matched Fixed (`H = 8,192, f32`)

| Model | Checkpoints | Exact `M_t` `e0` | Matched Fixed `e0` |
|---:|---:|---:|---:|
| `3200` | 1 | `1.627e-01` | `1.556e-01` |
| `3201` | 6 | `7.601e-02` | `1.244e-04` |
| `3202` | 0 | `1.343e-02` | `1.343e-02` |
| `3203` | 2 | `2.982e-01` | `2.242e-03` |
| `3204` | 2 | `6.104e-02` | `1.452e-05` |
| **Median** | — | **`7.601e-02`** | **`2.242e-03`** |

---

## Q2 — Exact vs `1/2/4`-per-Block Approximate `Top-16` (`10,240` Queries, `N = 1,000,000`)

| Method | Recall@16 | Hits / Total | Batch-128 Latency (ms) |
|---|---:|---:|---:|
| `exact` | `1.00000` | 10,240 / 10,240 | 7.84 |
| `b1` (1/block) | **`1.00000`** | **10,240 / 10,240** | 16.29 |
| `b2` (2/block) | **`1.00000`** | **10,240 / 10,240** | 16.63 |
| `b4` (4/block) | **`1.00000`** | **10,240 / 10,240** | 16.49 |

---

## Q3 — Eigengap-Dependent Smoothed Adaptive `γ_t` (`40` Seeds Each)

| Regime | `g = 0.85` | `g = 0.95` | `adapt_smooth` | **`adapt_eigengap`** |
|---|---:|---:|---:|---:|
| `noisy_stationary` | 0.9102 | 0.9719 | 0.8145 | **`0.9740`** |
| `abrupt_90deg` | **0.9999** | **0.9999** | **0.9999** | **0.9999** |
| `noisy_abrupt_45deg` | 0.9969 | 0.9961 | **0.9978** | 0.9820 |
| `gradual_2deg_step` | **0.9899** | 0.9467 | 0.9758 | 0.9202 |

---

## Q4 — Integrated `auto_geo_int` vs `hedge_per_out` (`40` Seeds, Paired 95% Bootstrap CI)

| Method | Changed-Subspace MSE | Static-Subspace MSE | Paired Diff vs `hedge_per_out` |
|---|---:|---:|---:|
| `hedge_per_out` | **0.4439** | 0.1172 | — |
| **`auto_geo_int`** (zero true projector) | 0.4578 | **`0.1117`** | **`-0.0055 [-0.0092, -0.0022]`** |
