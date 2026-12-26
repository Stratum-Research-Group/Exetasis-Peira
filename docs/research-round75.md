# Research Round 75 — Achievable `tr(P)/d` Promotion, Causal LRU Recall, BEIR NFCorpus Migration, `O(dr)` Matrix-Free Learning, and Unpredictable Audit Arrivals

- **Parent commit:** `9b45cd2f22a5d31e84a2541a57b14fd4235e4607` (Round 74)
- **Script:** [`research_round75.py`](../research_round75.py)
- **Artifact:** [`runs_v3/research_round75/results.json`](../runs_v3/research_round75/results.json)
  (`results.json` SHA-256: `65327d2a2e72f2a916f4850e8b12546e6e630ef856c454cd36fffc8018bbfc0e`, verified against [`MANIFEST.sha256`](../runs_v3/research_round75/MANIFEST.sha256))
- **Runtime / Device:** `10.63 s` on RTX 5060 Ti (`cuda`, `HF_HUB_OFFLINE=1`)

## Summary

| # | Priority | Investigation | Key Finding | Verdict |
|---|---|---|---|---|
| **Q1** | Critical | Mathematically achievable `tr(P)/d` promotion (`20` seeds) | Computes exact unit-norm bound (`0.568` at `t=112`). **`100.0%` fired by `trace(P)/d`** across all `τ_P ∈ {1.50, 1.80, 2.50, 4.00}` (`τ_P = 1.50`: **`all = 0.0572, late = 0.0125`** at `104.6` steps). | **Pass (`100%` genuine triggers)** |
| **Q2** | Critical | Causally validated historical recall & false-switch protection | Fixes R74 post-hoc overwrite (`first_ret = 0.3986 == 0.3986`). With 2-step confirmation: **`0.00` false switches** on `long_domains` and `next15: 0.1476 → 0.1085` on `historical_recall` (`hits = 0.35`). | **Pass (strictly causal)** |
| **Q3** | High | Second independent BEIR dataset (**NFCorpus**, `1,000+` docs) | Strictly cumulative `global_fixed_zscore` transfers with zero tuning: **`f = 0.75`: `R@1: 0.050 → 0.113` (`2.26×`), `MRR: 0.071 → 0.155` (`2.18×`)**. | **Pass (2nd real dataset)** |
| **Q4** | High | Genuine `O(dr)` matrix-free provisional learning (`r = 16`) | Zero `d × d` matrices anywhere. At **`d = 384`**: **`24.0×` smaller (`1.18 MB → 49.2 KB`)**, **`19.0 µs/step`** (`6.63×` faster than R74 dense RLS `125.9 µs`), `last40 = 0.104`. | **Pass** |
| **Q5** | Medium | Online auditing under unpredictable arrivals (`b = 0.25`) | `alternating`: **`94%`** of oracle (`48/48`); `uniform_shuffled`: **`83%`** (`44/46`); `bursty_15x15`: **`78%`** (`46/49`). | **Pass** |

---

## Q1 — Mathematically Achievable Autonomous Promotion (`20` Seeds, `d = 64, p0 = 100`)

Exact theoretical unit-norm lower bound `d / (d/p0 + t)`: `t=64 → 0.990`, `t=96 → 0.662`, `t=112 → 0.568`, `t=140 → 0.455`.

| `τ_P` | Fired by `trace(P)/d` | Mean Promotion Steps | Overall Err | Late Err |
|---:|---:|---:|---:|---:|
| **`1.50`** | **`100.0%`** | `104.6` | **`0.0572`** | **`0.0125`** |
| `1.80` | **`100.0%`** | `97.4` | `0.0575` | `0.0134` |
| `2.50` | **`100.0%`** | `87.2` | `0.0586` | `0.0157` |
| `4.00` | **`100.0%`** | `76.8` | `0.0622` | `0.0220` |

---

## Q2 — Causally Validated Historical Recall & False-Switch Protection (`20` Seeds)

| Regime | `first_return_err` (cache / no) | `next_15_err` (cache / no) | Mean Hits | False Hits |
|---|---:|---:|---:|---:|
| `historical_recall` | `0.3986` / `0.3986` | **`0.1085`** / `0.1476` | `0.35` | **`0.00`** |
| `long_domains` | `0.4119` / `0.4119` | `0.1470` / `0.1470` | `0.00` | **`0.00`** |

---

## Q3 — BEIR NFCorpus Cumulative Nested Migration (`MiniLM ↔ BGE-small`, `0` Reversions)

| `f_mig` | `uncal` `R@1` / `MRR` | **`global_fixed_zscore`** `R@1` / `MRR` |
|---:|---:|---:|
| `0.00` | `0.138` / `0.170` | `0.138` / `0.170` |
| `0.25` | `0.100` / `0.129` | **`0.125` / `0.157`** |
| `0.50` | `0.075` / `0.115` | **`0.113` / `0.149`** |
| `0.75` | `0.050` / `0.071` | **`0.113` / `0.155`** |
| `1.00` | `0.087` / `0.133` | `0.087` / `0.133` |

*(Native MiniLM on this 1,000-doc NFCorpus slice: `R@1 = 0.125, MRR = 0.168`.)*

---

## Q4 — Genuine `O(dr)` Matrix-Free Provisional Learning (`r = 16`, Zero `d×d` Matrices)

| `d` | Dense RLS Bytes | `O(dr)` Bytes | Compression | Mean Err | `last_40` Err | `µs/step` |
|---:|---:|---:|---:|---:|---:|---:|
| `64` | `32,768 B` | `8,192 B` | `4.0× ↓` | `0.293` | `0.202` | `10.8` |
| `128` | `131,072 B` | `16,384 B` | `8.0× ↓` | `0.221` | `0.146` | `13.3` |
| `256` | `524,288 B` | `32,768 B` | `16.0× ↓` | `0.172` | `0.120` | `16.7` |
| **`384`** | **`1,179,648 B`** | **`49,152 B`** | **`24.0× ↓`** | `0.151` | **`0.104`** | **`19.0`** |

---

## Q5 — Online Token-Bucket Auditing Under Unpredictable Arrivals (`b = 0.25`)

| Arrival Pattern | `cap = 5` MSE (`caught`, `% oracle`) | `cap = 20` MSE (`caught`, `% oracle`) |
|---|---|---|
| `alternating` | **`2.544`** (`48/48`, `94%`) | **`2.544`** (`48/48`, `94%`) |
| `uniform_shuffled` | `2.683` (`44/46`, `83%`) | `2.683` (`44/46`, `83%`) |
| `bursty_15x15` | `2.744` (`46/49`, `78%`) | `2.741` (`46/49`, `78%`) |

## Reproducibility

```bash
PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ~/clutch-venv/bin/python research_round75.py
```

Historical baselines (`runs/`, `runs_v3/A4/`, `runs_v3/ledger.csv`) were not modified.
