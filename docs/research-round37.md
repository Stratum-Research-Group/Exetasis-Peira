# Research Round 37 — 10M Real-Derived Retrieval, Real-Embedding Geometry Gap, Causal 65k Checkpointing, Unified Controller, and Large Verifier Benchmark

- **Parent commit:** `592185e10df25fe32be3e81f5a2e53ab3dde306e` (Round 36)
- **Script:** [`research_round37.py`](../research_round37.py) (`script_sha256` recorded inside `results.json`)
- **Artifact:** [`runs_v3/research_round37/results.json`](../runs_v3/research_round37/results.json)
  (`results.json` SHA-256: `261b1ed2bbbc2e173e4cd76dd4e38aaf7c10d335777b66214b32a33ac6c0e8fb`, verified against [`MANIFEST.sha256`](../runs_v3/research_round37/MANIFEST.sha256))
- **Elapsed runtime:** `261.84 s`

## Summary

| Item | Result | Verdict |
|---|---|---|
| **Q1 — 10M real-derived retrieval** (`SciFact` tiled + `σ=0.015` perturbed, `d=384`, `1,024` queries) | `218.0 B/vec`, **`2,896.1 QPS` score-only**, **`1,010.0 QPS` score + `b2` top-16** (`63.36 ms/64q`), **`b2` top-16 overlap = `1.00000`, exact set equality = `1.0000`** | **Passed (simultaneous throughput + full set fidelity)** |
| **Q2 — Real SciFact SVD-16 geometry gap & repeated shifts** (`30` seeds) | Root cause: weak eigengap (`0.0621` single, `0.0595` repeated 3-shift). `geo_adaptive_blend` closes ~80% of the gap (`0.2998→0.2907` single; `0.2781→0.2670` repeated) but still trails `hedge_per_out` (`0.2883` / `0.2643`). | **Diagnosed; negative result remains** |
| **Q3 — Causal adaptive checkpointing through `H=65,536`** (`5` trained float64 models) | Causal equal-log-gain cuts worst-segment `log||J^{-1}||_2` sum by `1.02×` (`K=4`), `1.05×` (`K=8`), `1.12×` (`K=16`), but **both** fixed and causal hit the `2.00` error-bound ceiling under the loose per-step norm product. | **Partial (bound too loose at `K≤16`)** |
| **Q4 — Unified autonomous subspace controller** (`5` regimes, `40` seeds) | `unified_auto` (`mean=0.9854, min=0.9722`) beats `fixed_0.97` (`0.9807 / 0.9702`) and matches it on stationary noise (`0.9993` vs `0.9994`), **but loses to `fixed_0.85`** (`mean=0.9945, min=0.9891`). | **Negative result** |
| **Q5 — Large-scale verifier benchmark** (`n=240` structured + `n=40` SciFact prose) | Structured: **`SV=220/240 (0.917)`**, `NLI=135/240 (0.562)`, `Hybrid=220/240 (0.917)` (`40/40` on 5/6 categories; `20/40` on `logical_condition` due to `"increases"` vs `"enhances"` synonym mapping). Real SciFact prose (`n=40`): `SV` parsed **`2/40` (5.0%)**. | **Passed on structured; clear prose-coverage boundary** |

---

## Q1 — 10M Real-Embedding-Derived Retrieval with Simultaneous Top-16 & QPS

- **Corpus construction (explicit caveat):** `10,000,000` vectors derived from the `5,183` real BEIR/SciFact `all-MiniLM-L6-v2` abstract embeddings via random sampling, Gaussian perturbation (`σ=0.015`), and L2 renormalization (`d=384`). Preserves real embedding norm/scale statistics; **not** `10M` distinct human-authored documents.
- **Queries:** `1,024` queries (`16 × 64` batches) cycled from the `300` real SciFact test queries with `σ=0.002` jitter.
- **Actual packed footprint:** `218.0 B/vec` (`2.18 GB` total in GPU memory).

| Metric | Value |
|---|---:|
| Score-only throughput | **2,896.1 QPS** |
| Score + `b2` two-pass `top-16` throughput | **1,010.0 QPS** (`63.36 ms` / 64 queries) |
| `b1` mean `top-16` set overlap / exact equality | `0.99225` / `0.8838` |
| **`b2` mean `top-16` set overlap / exact equality** | **`1.00000` / `1.0000`** |

---

## Q2 — Geometric Memory Generalization Gap & Repeated Shifts on Real SciFact SVD-16 Embeddings

Evaluated over `30` seeds (`T=1,600` single shift at `960`; `T=3,072` repeated 3-shift at `960, 1680, 2400`; 15% sign-flip corruption).

| Scenario | `mean_eigengap_ratio` | `raw_adaptive` | `hedge_per_out` | `auto_geo_int` | `geo_adaptive_blend` | `blend − hedge` (95% CI) |
|---|---:|---:|---:|---:|---:|---|
| `single_shift` | `0.0621` | 0.3692 | **0.2883** | 0.2998 | 0.2907 | `+0.00235 [+0.00047, +0.00422]` |
| `repeated_3shift` | `0.0595` | 0.3419 | **0.2643** | 0.2781 | 0.2670 | `+0.00275 [+0.00116, +0.00441]` |

- **Diagnosis:** The real SciFact SVD-16 error covariance has a very weak eigengap (`0.0595`–`0.0621`), so hard 4/4 `eigh` subspace splitting adds estimation noise.
- **Effect of causal blending (`geo_adaptive_blend`):** Automatically cuts the gap to `hedge_per_out` by ~80% in both single-shift and repeated-shift streams, but does **not** beat `hedge_per_out` on this low-eigengap real embedding stream.

---

## Q3 — Strictly Causal Adaptive Checkpointing through `H=65,536` (`5` Trained Float64 Models)

Five `d=8` state-dependent Cayley-clutch models were trained and rolled out in `float64` through `H=65,536` with three stiffness bursts (`8000, 27000, 51000`). Checkpoints were placed either at fixed equal strides or causally by equal accumulated `log||J_t^{-1}||_2` (Sherman–Morrison bound).

| Budget `K` | Fixed median max segment `log_g` | Causal median max segment `log_g` | Reduction ratio | Worst-case err bound (fixed / causal) |
|---:|---:|---:|---:|---|
| `4` | 2090.03 | 2044.44 | `1.02×` | `2.00e+00` / `2.00e+00` |
| `8` | 1196.51 | 1135.89 | `1.05×` | `2.00e+00` / `2.00e+00` |
| `16` | 671.50 | 601.42 | `1.12×` | `2.00e+00` / `2.00e+00` |

**Honest takeaway:** Even with causal burst-aware placement reducing segment log-gain by `1.02×`–`1.12×`, the cumulative per-step norm upper bound over `H=65,536` is far too conservative for `K ≤ 16`. Future work must replace the scalar norm product with tighter directional/matrix-product sensitivity bounds (`M_t = M_{t-1} J_t^{-1}` directly) and/or evaluate higher budgets.

---

## Q4 — Unified Autonomous Subspace Controller vs Fixed Retention (`5` Regimes, `40` Seeds)

| Method | Mean (all 5) | Worst regime | `stat` | `grad` | `abru` | `peri` | `reve` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `fixed_0.50` | 0.9879 | 0.9876 | 0.9882 | 0.9882 | 0.9876 | 0.9877 | 0.9880 |
| `fixed_0.70` | 0.9931 | 0.9919 | 0.9939 | 0.9937 | 0.9926 | 0.9919 | 0.9935 |
| **`fixed_0.85`** | **0.9945** | **0.9891** | 0.9972 | **0.9962** | **0.9940** | **0.9891** | **0.9957** |
| `fixed_0.92` | 0.9918 | 0.9807 | 0.9986 | 0.9947 | 0.9920 | 0.9807 | 0.9932 |
| `fixed_0.97` | 0.9807 | 0.9702 | **0.9994** | 0.9777 | 0.9811 | 0.9702 | 0.9749 |
| `unified_auto` | 0.9854 | 0.9722 | 0.9993 | 0.9849 | 0.9886 | 0.9722 | 0.9820 |

**Honest takeaway:** `unified_auto` tracks the top stationary-noise score (`0.9993` vs `0.9994`) but over-smooths under gradual/periodic/reversing drift, so **`fixed_0.85` remains the strongest single baseline**.

---

## Q5 — Large-Scale Structured Scientific Verifier (`n=240`) & SciFact Prose Coverage (`n=40`)

| Category (`n=40` each) | `scientific_verifier.py` | `nli-MiniLM2-L6-H768` | Hybrid (`SV → NLI`) |
|---|---:|---:|---:|
| `passive_direction` | **40/40** | 20/40 | **40/40** |
| `unit_conversion` | **40/40** | 20/40 | **40/40** |
| `context_interval` | **40/40** | 0/40 | **40/40** |
| `corr_vs_causation` | **40/40** | 20/40 | **40/40** |
| `contradiction` | **40/40** | **40/40** | **40/40** |
| `logical_condition` | 20/40* | **35/40** | 20/40* |
| **Total (`n=240`)** | **220/240 (91.7%)** | **135/240 (56.2%)** | **220/240 (91.7%)** |

\*In `logical_condition`, the 20 misses came from the template pairing `"increases"` with `"enhances"`. In `scientific_verifier.py`, `"enhances"` canonicalizes to `"improves"`, so the verifier returned `('insufficient', 'relation_mismatch')` rather than treating `"increases"` and `"enhances"` as synonyms.

- **Real SciFact natural prose (`n=40` pairs):** `scientific_verifier.py` parsed **`2/40` (5.0%)**; `nli-MiniLM2-L6-H768` produced `{'supported': 2, 'contradicted': 7, 'neutral': 31}`. This confirms the practical boundary: symbolic verification requires upstream structured relation extraction on free-form abstracts, while pretrained NLI handles unnormalized prose but misses symbolic units, directionality, intervals, and context scoping.

---

## Reproducibility

```bash
PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ~/clutch-venv/bin/python research_round37.py
```

Historical baselines (`runs/`, `runs_v3/A4/`, `runs_v3/ledger.csv`) were not modified.
