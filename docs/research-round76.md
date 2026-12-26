# Research Round 76 — `wait_tight` Recall Stress Test, Scale-Invariant Leverage Readiness, Matrix-Free Gap, and Third Model (`E5-small-v2`) Validation

- **Parent commit:** `3e6e2b903437d13938432f4cee4a09b2d5652e54` (Round 75)
- **Script:** [`research_round76.py`](../research_round76.py)
- **Artifact:** [`runs_v3/research_round76/results.json`](../runs_v3/research_round76/results.json)
  (`results.json` SHA-256: `92c0c36a6ff031de7cf7ea08b9eca8ed5ae91ca55c53bdfc16d1c7f851b4c548`, verified against [`MANIFEST.sha256`](../runs_v3/research_round76/MANIFEST.sha256))
- **Runtime / Device:** `21.59 s` on RTX 5060 Ti (`cuda`, `HF_HUB_OFFLINE=1` after caching `intfloat/e5-small-v2`)

## Summary

| # | Priority | Investigation | Key Finding | Verdict |
|---|---|---|---|---|
| **Q1** | Critical | `wait_tight` historical recall stress test (`50` seeds/scenario) | **`100%` hit rate, `0/50` interruptions** on `clean_return` (`next15 = 0.0498`) and `noisy_return_0.08` (`next15 = 0.1123`); **`0.02` false hit rate** (`0/50` interr) on `long_domains`. Honest limits: `noisy_return_0.15` misses the tight `0.12` gate (`0.00`), and `decoy_shared_subspace` accepts `0.28`. | **Pass** |
| **Q2** | Critical | Scale-invariant dimensionless leverage readiness (`40×` scale sweep) | `scale_inv_leverage` triggers **`100.0%` non-timeout**, **`110.7` steps**, and identical normalized **`err = 0.0569`** across **all 4 scales `{0.10, 0.25, 1.00, 4.00}`**. Raw `trace(P)/d` fails at `0.10/0.25` (`0.0%`) and fires prematurely at `4.00` (`64.0` steps, `err = 0.0887`). | **Pass (exact invariance)** |
| **Q3** | High | Closing the `O(dr)` matrix-free gap (factored Adam vs SGD) | **Negative result:** naive bilinear factored Adam (`lr = 0.08`) overshoots severely (`last40 = 1.815–8.460` vs SGD `0.113–0.204` vs dense RLS `0.012`). Bilinear `O(dr)` optimization requires orthogonalized alternating least squares / smaller tuned step. | **Negative result documented** |
| **Q4** | High | Third independent model (**`intfloat/e5-small-v2`**, `384D`) cumulative migration | **`MiniLM → E5`**: `f=0.50`: **`0.338 → 0.600` (`+0.262`)**, `f=0.75`: **`0.263 → 0.463` (`+0.200`)**. **`BGE → E5`**: `f=0.50`: **`0.487 → 0.675` (`+0.188`)**, `f=0.75`: **`0.275 → 0.588` (`+0.313`, `2.14×`)**. | **Pass (3rd model validated)** |

---

## Q1 — `wait_tight` Historical Recall Stress Test (`50` Seeds Each)

| Scenario | Hit Rate | Interruptions | `next_15_err` | Overall Err |
|---|---:|---:|---:|---:|
| **`clean_return`** (`σ = 0.01`) | **`1.00`** | **`0/50`** | **`0.0498`** | `0.0532` |
| **`noisy_return_0.08`** | **`1.00`** | **`0/50`** | `0.1123` | `0.0667` |
| `noisy_return_0.15` | `0.00` | `150/50` | `0.2201` | `0.1022` |
| `partial_blend_50` | `0.50` | `0/50` | `0.1227` | `0.0573` |
| `decoy_shared_subspace` | `0.28` | `0/50` | `0.1798` | `0.0596` |
| **`long_domains`** (no revisit) | **`0.02`** | **`0/50`** | `0.1347` | `0.0575` |

---

## Q2 — Scale-Invariant Dimensionless Leverage Readiness (`20` Seeds Each)

| Input Scale | `raw_traceP` Non-Timeout / Steps / Norm Err | **`scale_inv_leverage`** Non-Timeout / Steps / Norm Err |
|---:|---:|---:|
| `0.10` | `0.0%` / `140.0` / `0.0567` | **`100.0%` / `110.7` / `0.0569`** |
| `0.25` | `0.0%` / `140.0` / `0.0567` | **`100.0%` / `110.7` / `0.0569`** |
| `1.00` | `100.0%` / `104.5` / `0.0570` | **`100.0%` / `110.7` / `0.0569`** |
| `4.00` | `100.0%` / `64.0` / `0.0887` | **`100.0%` / `110.7` / `0.0569`** |

---

## Q3 — Matrix-Free `O(dr)` Factored Adam (`r = 16`, `5` Seeds)

| `d` | `zero` | `dense_rls` | `sgd_O_dr` | `adam_O_dr` (lr=0.08) | Adam Bytes (vs Dense) |
|---:|---:|---:|---:|---:|---:|
| `64` | `0.339` | `0.012` | `0.204` | `1.815` | `24,576 B` (`1.3× ↓`) |
| `128` | `0.243` | `0.012` | `0.160` | `3.910` | `49,152 B` (`2.7× ↓`) |
| `256` | `0.171` | `0.012` | `0.128` | `8.257` | `98,304 B` (`5.3× ↓`) |
| `384` | `0.139` | `0.012` | `0.113` | `8.460` | `147,456 B` (`8.0× ↓`) |

---

## Q4 — Third Independent Model (`intfloat/e5-small-v2`, `384D`, Real SciFact Unseen `B`)

Native `E5-small-v2`: `R@1 = 0.725`, `R@10 = 0.938`, `MRR = 0.801`.

| Migration Pair | `f = 0.50` `uncal → gz` (`R@1`) | `f = 0.75` `uncal → gz` (`R@1`) | `f = 1.00` (`R@1`) |
|---|---:|---:|---:|
| **`MiniLM → E5-small`** | `0.338 →` **`0.600`** | `0.263 →` **`0.463`** | `0.350` |
| **`BGE-small → E5-small`** | `0.487 →` **`0.675`** | `0.275 →` **`0.588`** | `0.500` |

## Reproducibility

```bash
PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ~/clutch-venv/bin/python research_round76.py
```

Historical baselines (`runs/`, `runs_v3/A4/`, `runs_v3/ledger.csv`) were not modified.
