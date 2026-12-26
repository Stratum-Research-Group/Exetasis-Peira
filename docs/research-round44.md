# Research Round 44 — Reversible Selective Forgetting, Evidence Integrity, Autonomous Hysteresis, Checkpoint Cost, and Top-10 Reranking

- **Parent commit:** `6b510d37ee06eeca0172cf4dfe5a84160b18b012` (Round 43)
- **Script:** [`research_round44.py`](../research_round44.py)
- **Artifact:** [`runs_v3/research_round44/results.json`](../runs_v3/research_round44/results.json)
  (`results.json` SHA-256: `5f933511e027d6bfb8ccafe3074e1b47eb27cf6a0e6412f8cbbe66f407919eb5`, verified against [`MANIFEST.sha256`](../runs_v3/research_round44/MANIFEST.sha256))
- **Elapsed runtime:** `143.48 s`

## Summary

| Priority | Investigation | Key Finding | Verdict |
|---|---|---|---|
| **Critical** | **Q1 — Reversible selective forgetting** (`30` seeds, real SciFact SVD-16) | Clear **3-state separation**: at `Δt=640`, active output MSE rises to **`0.9243`** (suppressed), restored router recovers **`0.8478`** (`-0.0765`, peak `-0.1282` at `Δt=64`), and independent ridge probe recovers **`0.2642`** vs zero baseline **`1.0671`** (**`75.2%` dormant knowledge retained**!). | **Closed** |
| **Critical** | **Q2 — Scientific evidence integrity** (`n=209` AI2 SciFact dev) | **`gold_doc` (`128`): `bin_acc=0.734`** vs **`alt_doc` (`81`): `0.481`**. Counterfactual unrelated evidence flips **`91.4%`** of 3-way NLI verdicts to `neutral` (**`0.0%` false `supported`**, `8.6%` false `contradicted`). | **Closed** |
| **High** | **Q3 — Autonomous hysteresis** (`80` seeds, randomized disturbances) | **`v4_hyst_fixed`** wins (`ov=0.9874`, `7.40` events, `46.36` steps, `5.7`-step recovery vs `7.6` for `fixed_0.85`). `v5_auto_hyst` (`0.9863`) beats `v2`/`v3` but slightly trails `v4`. | **Closed** |
| **High** | **Q4 — Reversible memory cost** (`H=65,536`, `K ∈ {8,16,32}`) | `0` solver failures everywhere. Adaptive costs **`~2.1×` forward time** (`~1,040 ms` vs `~480 ms`) for similar reverse time (`~3.6 s`) and `1e-13`–`1e-14` error. **Fixed equal-stride is the better default** on well-conditioned trajectories. | **Closed** |
| **High** | **Q5 — Top-10 SciFact reranking** (`5,183` abstracts, `n=209`) | **`lexical_bm25lite`** jumps **`R@1: 0.565 → 0.665` (`+10.0 pp`)** and **`MRR@10: 0.677 → 0.743`** at **`0.05 ms/q`**. `nli_relevance_rerank` degrades (`R@1=0.469`, `20.19 ms/q`). | **Closed** |

---

## Q1 — Reversible Selective Forgetting (`Active / Dormant / Probe`, `30` Seeds)

MSE against the **old pre-erasure `Q0` target** (`baseline_zero_q0 = 1.0671`; lower = more recoverable):

| `Δt` post-erasure | `active` (`auto_geo_int`) | `restored` (router only, no retrain) | `restored − active` | `independent_probe` (ridge on frozen experts) | `Q1_static` MSE |
|---:|---:|---:|---:|---:|---:|
| `8` | 0.1469 | **0.1246** | `-0.0223` | **0.0546** (`94.9%` retained) | 0.1116 |
| `64` | 0.5525 | **0.4243** | **`-0.1282`** | **0.0969** (`90.9%` retained) | 0.1488 |
| `256` | 0.8222 | **0.7125** | `-0.1097` | **0.1772** (`83.4%` retained) | 0.1051 |
| `640` | 0.9243 | **0.8478** | `-0.0765` | **0.2642** (`75.2%` retained) | **0.0918** |

---

## Q2 — Scientific Evidence Integrity (`n=209` AI2 SciFact Dev)

- **2B — Gold vs alternative retrieved document:**
  - Gold doc hit (`n=128`): **`bin_acc = 0.734`**
  - Alternative doc (`n=81`): `bin_acc = 0.481` (near random chance — confirming decisions rely on retrieving the true supporting document).
- **2C — Counterfactual unrelated evidence replacement:**
  - `3way → neutral`: **`0.914`**
  - `3way false_supported`: **`0.000`**
  - `3way false_contradicted`: `0.086`
  - `3way unchanged`: `0.646` (primarily pairs that were already `neutral`).
  - `binary unchanged`: `0.636`.

---

## Q3 — Autonomous Hysteresis Under Randomized Disturbances (`80` Seeds)

| Controller | Overall | `false_events` | `adapt_steps` | Recovery (`≥0.98`) | Runtime |
|---|---:|---:|---:|---:|---:|
| `fixed_0.85` | 0.9860 | `0.00` | `0.00` | `7.6` | `21.6 ms` |
| `v2_no_delay` | 0.9817 | `7.99` | `57.96` | **`3.4`** | `23.6 ms` |
| `v3_delay_only` | 0.9860 | `7.71` | `50.11` | `4.9` | `22.2 ms` |
| **`v4_hyst_fixed`** | **`0.9874`** | **`7.40`** | **`46.36`** | `5.7` | `21.8 ms` |
| `v5_auto_hyst` | 0.9863 | `7.65` | `49.45` | `5.1` | `21.8 ms` |

---

## Q4 — Reversible Memory Computational Cost (`H=65,536, d=8`)

| Regime | `K` | `fixed` (`fwd / rev / err`) | `adaptive` (`fwd / rev / err`) | Non-conv |
|---|---:|---|---|---:|
| `uniform` | `8` | `489 ms / 3,627 ms / 2.526e-13` | `1,011 ms / 3,553 ms / 4.808e-13` | `0 / 0` |
| `uniform` | `16` | `464 ms / 3,473 ms / 7.246e-14` | `1,120 ms / 3,867 ms / 2.334e-13` | `0 / 0` |
| `uniform` | `32` | `473 ms / 3,550 ms / 8.393e-14` | `1,009 ms / 3,662 ms / 5.708e-14` | `0 / 0` |
| `clustered` | `8` | `477 ms / 3,536 ms / 2.526e-13` | `1,006 ms / 3,600 ms / 2.360e-13` | `0 / 0` |
| `clustered` | `16` | `490 ms / 3,684 ms / 7.246e-14` | `1,029 ms / 3,583 ms / 2.334e-13` | `0 / 0` |
| `clustered` | `32` | `499 ms / 3,550 ms / 8.393e-14` | `1,041 ms / 3,613 ms / 5.708e-14` | `0 / 0` |

---

## Q5 — Reranking Top-10 SciFact Candidates (`5,183` Abstracts, `n=209`)

| Ranker | `R@1` | `R@5` | `R@10` | `MRR@10` | Rerank latency |
|---|---:|---:|---:|---:|---:|
| `dense_top10` | 0.565 | 0.842 | 0.900 | 0.677 | `0.00 ms/q` |
| **`lexical_bm25lite`** | **`0.665`** | 0.837 | 0.900 | **`0.743`** | **`0.05 ms/q`** |
| `hybrid_dense_lex` | 0.612 | **`0.852`** | 0.900 | 0.711 | `0.05 ms/q` |
| `nli_relevance_rerank` | 0.469 | 0.699 | 0.900 | 0.577 | `20.19 ms/q` |

---

## Reproducibility

```bash
HF_HOME=$HOME/.cache/exetasis_data/hf_cache PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ~/clutch-venv/bin/python research_round44.py
```

Historical baselines (`runs/`, `runs_v3/A4/`, `runs_v3/ledger.csv`) were not modified.
