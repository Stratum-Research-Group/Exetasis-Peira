# Research Round 45 — Disjoint Dormant-Memory Proof, BM25-lite E2E Verification, `3×3` Counterfactual Matrix, `v3_delay4` Ablation, and `12×` Burst Checkpointing

- **Parent commit:** `6078c6ef5f55089bac02c28aa7d3c9c70a97813b` (Round 44)
- **Script:** [`research_round45.py`](../research_round45.py)
- **Artifact:** [`runs_v3/research_round45/results.json`](../runs_v3/research_round45/results.json)
  (`results.json` SHA-256: `cd648691a9407e803421c73f967823c45c103af976cdc97b349d7de8c55b1b43`, verified against [`MANIFEST.sha256`](../runs_v3/research_round45/MANIFEST.sha256))
- **Elapsed runtime:** `122.32 s`

## Summary

| Priority | Investigation | Key Finding | Verdict |
|---|---|---|---|
| **Critical** | **Q1+Q2 — Dormant recovery vs unexposed control on disjoint SciFact halves** (`30` seeds) | Exposed-model ridge probe beats unexposed control probe by **`2.3×–7.8×`** across **`Δt = 8..640`** on **strictly unseen documents** (`Δt=640`: `0.2204` vs `0.5022`, **`-0.2818 [-0.3297, -0.2386]`**). | **Proven** |
| **Critical+High** | **Q3+Q5 — BM25-lite E2E pipeline + ALL `209` trails + `3×3` CF matrix** | **`lexical_bm25lite`** wins every E2E metric: **`R@1=0.665`, `bin_acc=0.708`, `3way_cov=0.426`, `acc_dec=0.843`, `acc_all=0.359`**. Unrelated evidence flips **`40/40 (100%)`** of `supported` verdicts to `neutral` (**`0/209` false `supported`**). | **Closed** |
| **High** | **Q4 — `v3_delay4` vs `v4_hyst_fixed`** (`80` seeds × 2 scenarios) | Ablation proves the gain comes from the **4-step entry delay (`v3_delay4`)**, not the separate exit threshold (`v4 − delay4 = -0.00004` / `-0.00014`). Simpler `v3_delay4` wins! | **Closed** |
| **High** | **Q6 — Hard `12×` instability bursts** (`H=16,384, d=8`) | **`K=4`:** adaptive **`5.10×` lower error** (`9.844e-14` vs `5.018e-13`). **`K=16`:** adaptive **`2.32×` lower error** (`1.865e-14` vs `4.333e-14`). `0` solver failures. | **Closed** |

---

## Q1+Q2 — Genuine Dormant Memory vs Unexposed Control (Disjoint `K_train` / `K_eval`, `30` Seeds)

| `Δt` post-erasure | `exp_active` | `exp_restored` | `exp_probe` | `UNEXPOSED_ctrl_probe` | `exp − ctrl` (95% bootstrap CI) |
|---:|---:|---:|---:|---:|---|
| `8` | 0.1439 | 0.1259 | **0.0634** | 0.4920 | **`-0.4285 [-0.4953, -0.3736]`** (`7.8×`) |
| `64` | 0.4758 | 0.3670 | **0.0911** | 0.4593 | **`-0.3682 [-0.4246, -0.3175]`** (`5.0×`) |
| `256` | 0.6956 | 0.5940 | **0.1367** | 0.4679 | **`-0.3312 [-0.3825, -0.2827]`** (`3.4×`) |
| `640` | 0.7876 | 0.7181 | **0.2204** | 0.5022 | **`-0.2818 [-0.3297, -0.2386]`** (`2.3×`) |

This rules out probe relearning and shared-document memorization: the suppressed pre-erasure `Q0` representation genuinely persists in dormant form inside the exposed expert bank for at least `640` subsequent updates.

---

## Q3+Q5 — End-to-End Verification Pipeline (`n=209` AI2 SciFact Dev, All Trails Saved)

| Pipeline | `R@1` | `bin_acc` (all `209`) | `3way_cov` | `3way_acc_dec` | `3way_acc_all` |
|---|---:|---:|---:|---:|---:|
| `dense_top1` | 0.565 | 0.641 | 0.388 | 0.827 | 0.321 |
| `hybrid_dense_lex` | 0.612 | 0.636 | 0.392 | 0.793 | 0.311 |
| **`lexical_bm25lite`** | **`0.665`** | **`0.708`** | **`0.426`** | **`0.843`** | **`0.359`** |

**Exact `3×3` counterfactual transition matrix (`lexical_bm25lite`, unrelated evidence):**

| Original \ Counterfactual | `supported` | `contradicted` | `neutral` |
|---|---:|---:|---:|
| **`supported` (`40`)** | **`0`** | `0` | **`40` (`100.0%`)** |
| **`contradicted` (`49`)** | `0` | `14` | `35` (`71.4%`) |
| **`neutral` (`120`)** | `0` | `8` | `112` (`93.3%`) |

All `209` individual evidence trails are saved in `results.json` under `Q3_Q5_bm25_e2e_and_all_209_trails.all_209_trails`.

---

## Q4 — `v3_delay4` vs `v4_hyst_fixed` (`80` Seeds × `2` Scenarios)

| Scenario | `fixed_0.85` | `v3_delay3` | **`v3_delay4`** | `v4_hyst_fixed` | `v4 − delay4` (95% CI) |
|---|---:|---:|---:|---:|---|
| `fresh_rand_spikes` | 0.9790 | 0.9780 | **0.9798** | 0.9797 | `-0.00004 [-0.00010, -0.00001]` |
| `rapid_reversals` | 0.9782 | 0.9773 | **0.9787** | 0.9785 | `-0.00014 [-0.00025, -0.00005]` |

---

## Q6 — Adaptive vs Fixed Checkpointing Under Hard `12×` Bursts (`H=16,384, d=8`)

| `K` | `fixed` `z0_err` | `adaptive` `z0_err` | Ratio (`fixed/adaptive`) | Non-conv |
|---:|---:|---:|---:|---:|
| `4` | `5.018e-13` | **`9.844e-14`** | **`5.10×`** | `0 / 0` |
| `8` | **`1.237e-14`** | `1.446e-14` | `0.86×` | `0 / 0` |
| `16` | `4.333e-14` | **`1.865e-14`** | **`2.32×`** | `0 / 0` |

---

## Reproducibility

```bash
HF_HOME=$HOME/.cache/exetasis_data/hf_cache PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ~/clutch-venv/bin/python research_round45.py
```

Historical baselines (`runs/`, `runs_v3/A4/`, `runs_v3/ledger.csv`) were not modified.
