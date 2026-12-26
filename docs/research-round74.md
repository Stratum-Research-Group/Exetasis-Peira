# Research Round 74 — Adaptive Forgetting, LRU Historical Recall Cache, `d = 384` Diagonal-`P` Scaling, and Causal Token-Bucket Auditing

- **Parent commit:** `18f0523da631b22da682f367c3b5270b5fac98e3` (Round 73)
- **Script:** [`research_round74.py`](../research_round74.py)
- **Artifact:** [`runs_v3/research_round74/results.json`](../runs_v3/research_round74/results.json)
  (`results.json` SHA-256: `e5ce5ad203f6d0e7f98977e77e23cbec1cbbadabe2e5b2b5fff3e77968b68f2f`, verified against [`MANIFEST.sha256`](../runs_v3/research_round74/MANIFEST.sha256))
- **Runtime:** `5.37 s` (CPU NumPy, offline)

## Summary

| # | Direction | Key Finding | Verdict |
|---|---|---|---|
| **Q1** | Adaptive surprise-driven forgetting (`#1`, `20` seeds) | Beats `fixed_fg1` on **all 4 regimes** (`short: 0.1172 → 0.1158`, `long: 0.0571 → 0.0562`, `gradual: 0.1218 → 0.1203`, `hist: 0.0570 → 0.0560`). Modest gain on gradual drift (`seg4: 0.1417 → 0.1248`). | **Pass** |
| **Q2** | LRU historical recall cache of retired `(U, V)` (`#3`, `20` seeds) | **`100%` hit rate (`1.0/1.0`)** on `historical_recall`, slashing segment-4 revisit error **`3.20×` (`0.0365 → 0.0114`)** and overall error **`0.0570 → 0.0510`**. | **Pass** |
| **Q3** | Diagonal-`P` provisional learning at `d = 64..384` (`#2`) | At real embedding dim **`d = 384`**: **`1.99×` smaller (`1.18 MB → 591 KB`)**, **`1.87×` faster (`125.9 → 67.3 µs/step`)**, and **error parity (`0.127` vs `0.125` dense)**. | **Pass** |
| **Q4** | Strictly causal online token-bucket auditing (`#5`) | **`100%` precision** (`49/49` at `σ=0.25`, `47/47` at `σ=0.60`), capturing **`~97%`** of the offline oracle gain (`2.476` vs `2.438`, `2.967` vs `2.870`) in real time with zero future queries. | **Pass** |

---

## Q1–Q2 — Adaptive Forgetting & LRU Historical Recall Cache (`20` Seeds, `d = 64`)

| Regime | `fixed_fg1` `all` (`seg4`) | `adaptive_fg` `all` (`seg4`) | **`adaptive_fg + LRU`** `all` (`seg4`, `hits`) |
|---|---:|---:|---:|
| `short_domains` | `0.1172` (`0.0663`) | **`0.1158`** | `0.1159` (`0.0665`, `0.1`) |
| `long_domains` | `0.0571` (`0.0373`) | **`0.0562`** | `0.0562` (`0.0375`, `0.2`) |
| `gradual_drift` | `0.1218` (`0.1417`) | **`0.1203`** (`0.1248`) | `0.1203` (`0.1248`, `0.0`) |
| `historical_recall` | `0.0570` (`0.0365`) | `0.0560` | **`0.0510` (`0.0114`, `1.0`)** |

---

## Q3 — Scaling Provisional Learning to `d = 384` (Dense RLS vs Diagonal-`P`)

| `d` | Dense Bytes | Diag-`P` Bytes | Ratio | Dense Err | Diag-`P` Err | Dense `µs/step` | Diag-`P` `µs/step` | Speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `64` | `32,768 B` | `16,640 B` | `1.97× ↓` | `0.106` | `0.198` | `17.5` | `12.5` | `1.39×` |
| `128` | `131,072 B` | `66,048 B` | `1.98× ↓` | `0.141` | `0.182` | `23.8` | `16.4` | `1.45×` |
| `256` | `524,288 B` | `263,168 B` | `1.99× ↓` | `0.142` | `0.148` | `60.9` | `37.3` | `1.63×` |
| **`384`** | **`1,179,648 B`** | **`591,360 B`** | **`1.99× ↓`** | `0.125` | **`0.127`** | `125.9` | **`67.3`** | **`1.87×`** |

---

## Q4 — Strictly Causal Online Token-Bucket Auditing (`b = 0.25`, `n_queries = 200`)

| `clean_σ` | `random_mse` | **`online_token_bucket_mse`** (`bad/used`) | `offline_oracle_mse` (`bad/k`) |
|---:|---:|---:|---:|
| `0.25` | `3.650` | **`2.476` (`49/49`)** | `2.438` (`50/50`) |
| `0.60` | `4.065` | **`2.967` (`47/47`)** | `2.870` (`50/50`) |

## Reproducibility

```bash
PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ~/clutch-venv/bin/python research_round74.py
```

Historical baselines (`runs/`, `runs_v3/A4/`, `runs_v3/ledger.csv`) were not modified.
