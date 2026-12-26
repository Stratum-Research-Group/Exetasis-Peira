# Research Round 78 — Unified `manifold_v1.py` Reference Module & End-to-End Benchmark

- **Protocol:** `research_round78_manifold_v1`
- **Base commit:** `3d3a84d5bddba634e80fa83fdab2ddf78ea94ec4`
- **Reference module:** [manifold_v1.py](../manifold_v1.py) (`sha256: 9fea2e0f74cad7d752861461d7a89473397c8b5c900e9317da63ffd67ce6a1ce`)
- **Unit tests:** [test_manifold_v1.py](../test_manifold_v1.py) (`Ran 4 tests in 0.049s — OK`)
- **Benchmark script:** [research_round78.py](../research_round78.py) (`sha256: bd5774148ba89e206befa288c01667bccf42f47b3989e9bf839037391132e01c`)
- **Artifact:** [runs_v3/research_round78/results.json](../runs_v3/research_round78/results.json) (`sha256: 6d4a309e6f0a0313e50643070e4929a47dbc359c36918cdb2a88b981d1c4f85f`, verified via `MANIFEST.sha256`)
- **Runtime:** `16.82 s` (`CUDA` on RTX 5060 Ti, exit `0`)

---

## Architecture — `manifold_v1.py`

Integrates the 5 validated mechanisms behind one clean, typed API (`ManifoldV1`):

1. **`AdaptiveManifoldOperator`**: strictly causal predict-then-update wrapper combining `wait_tight` 2-step LRU historical recall, scale-invariant dimensionless leverage readiness (`h_t = xᵀPx / (1 + xᵀPx)` EMA), provisional streaming RLS (allocated only while adapting and freed immediately upon promotion), and `power_iter` subspace-iteration low-rank consolidation into `(U, V)` factors.
2. **`RollingIndexMigrator`**: exact orthogonal / semi-orthogonal Procrustes polar-factor alignment (`QᵀQ = I`) + `global_fixed_zscore` calibration fit once on unlabelled pool probes, with zero reversions.
3. **`TokenBucketAuditor`**: causal two-means dispersion + polarity scoring with token-bucket rate limiting and sliding quantile thresholding.

---

## E1 — Unified Operator Stream (`d = 64`, `[2, 4, 8, 16, 2]`, `20` seeds)

| Metric | Value |
| :--- | ---: |
| Frozen `F0` mean error | `0.2284` |
| `ManifoldV1` mean error | **`0.0523` (`4.37× ↓`)** |
| `next_15` return error | **`0.0476`** |
| Historical return `hit_rate` (`wait_tight`) | **`1.00`** (`20/20`) |
| `scale_inv_leverage` non-timeout fraction | **`100.0%`** |
| Mean idle / peak dynamic bytes | `15,360 B` / `39,936 B` |
| Mean step latency | **`14.8 µs/step`** |

**40× input-scale invariance check (seed `78100`):**

| Input norm scale | `norm_all_err` | `non_timeout_frac` | `cache_hits` |
| ---: | ---: | ---: | ---: |
| `0.10` | `0.05180086` | `1.00` | `1` |
| `1.00` | `0.05180086` | `1.00` | `1` |
| `4.00` | `0.05180086` | `1.00` | `1` |

Identical to 7+ significant digits across a `40×` input norm range, with `F_temp` / `P_temp` freed immediately after every promotion.

---

## E2 — Unified `TokenBucketAuditor` (`budget = 0.25`, `cap = 20`, `200` claim groups)

Reference baselines: `random_mse = 3.852`, `offline_oracle_mse = 2.695`.

| Arrival pattern | `mse` | `caught / used` | Precision | `%` of offline oracle gain |
| :--- | ---: | ---: | ---: | ---: |
| `alternating` | **2.703** | `47 / 47` | **100.0%** | **99%** |
| `uniform_shuffled` | **2.888** | `45 / 46` | **97.8%** | **83%** |
| `bursty_15x15` | **2.840** | `44 / 47` | **93.6%** | **88%** |

---

## E3 — Unified `RollingIndexMigrator` on Real BEIR SciFact Unseen Shard `B` (`0` reversions)

### `all-MiniLM-L6-v2` (384D) → `BAAI/bge-small-en-v1.5` (384D)
- `orth_err = 1.665e-15` | Native target: `R@1 = 0.763`, `R@10 = 0.938`, `MRR = 0.833`

| `f_mig` | `uncal R@1 / MRR` | `gz R@1 / MRR` | Gain (`ΔR@1 / ΔMRR`) |
| ---: | ---: | ---: | ---: |
| `0.00` | `0.763 / 0.833` | `0.763 / 0.833` | `0.000 / 0.000` |
| `0.25` | `0.625 / 0.690` | **`0.725 / 0.802`** | `+0.100 / +0.112` |
| `0.50` | `0.500 / 0.564` | **`0.663 / 0.750`** | `+0.163 / +0.187` |
| `0.75` | `0.363 / 0.464` | **`0.500 / 0.654`** | `+0.138 / +0.190` |
| `1.00` | `0.413 / 0.594` | `0.413 / 0.594` | `0.000 / 0.000` |

### `all-MiniLM-L6-v2` (384D) → `BAAI/bge-base-en-v1.5` (768D, semi-orthogonal)
- `orth_err = 1.998e-15` | Native target: `R@1 = 0.813`, `R@10 = 0.938`, `MRR = 0.862`

| `f_mig` | `uncal R@1 / MRR` | `gz R@1 / MRR` | Gain (`ΔR@1 / ΔMRR`) |
| ---: | ---: | ---: | ---: |
| `0.00` | `0.813 / 0.862` | `0.813 / 0.862` | `0.000 / 0.000` |
| `0.25` | `0.638 / 0.717` | **`0.738 / 0.810`** | `+0.100 / +0.092` |
| `0.50` | `0.500 / 0.600` | **`0.675 / 0.757`** | `+0.175 / +0.157` |
| `0.75` | `0.350 / 0.507` | **`0.513 / 0.656`** | `+0.163 / +0.149` |
| `1.00` | `0.425 / 0.581` | `0.425 / 0.581` | `0.000 / 0.000` |

---

## Known Limits & Open Engineering Work
- During active adaptation, `AdaptiveManifoldOperator` temporarily allocates dense `d × d` `(F_temp, P_temp)` before freeing them on promotion; Round 77 Q1 confirmed naive tangent-step `O(dr + r²)` alternating RLS does not yet match dense RLS accuracy.
- `wait_tight` uses a fixed normalized gate (`wait_abs_norm = 0.12`), which works well for `σ ≤ 0.08` (R76 Q1) but misses `σ = 0.15` high-noise returns.
- At `f_mig = 1.00`, semi-orthogonal Procrustes `384D → 768D` is bounded by the rank ceiling of mapping a `384D` source into half of a `768D` target (`52.3%` of native BGE-base-768D `R@1`).
