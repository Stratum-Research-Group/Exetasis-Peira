# Research Round 119 (Part 3) — Retrieval, Forecasting, and Integrated Shadow Run (#11–#18)

Completes items **#11–#18** from review commit `2b5c73e54792daf43de787e667e5971d8edbaf9f` against parent `717032fd8dee2543f383c4aaac7c79a49ceca53a`.

## Summary

- **Script:** `research_round119_final.py` (`OPENBLAS_NUM_THREADS=2`, `6.54s`).
- **Artifact:** `runs_v3/research_round119_final/results.json` (`SHA-256: 36d648ad381ddf07e1305cacad1c7a863f0474ac310ceac34a40eb2c7b21ee4a`).

## #11 · End-to-end retrieval economics (`N = 10,000, d = 384`, 50 queries)

- **Storage:** `FP32 = 15,360,000 B`, `INT4 = 1,940,000 B` (**87.4% smaller**), directional side data `= 80,000 B`.
- **Agreement & checks:** `dir_agree = 50/50 (100%)`, `dir_mean_checks = 1,030 / 10,000` (`10.3%`).
- **Latency (in-RAM Python):** `fp32_batch_ms = 2.69 ms` (BLAS) vs `dir_batch_ms = 76.51 ms` (scalar loop). Hot-memory footprint is the measured advantage; end-to-end speed requires vectorized/compiled reranking or cold-tier backing reads.

## #12 · Geometric block pruning (`N = 10,000`)

Unclustered isotropic 384D tiles (`tile ∈ {64, 128, 256}`): `avg_skipped_frac = 0.000`, `agree = 50/50`. Clustered/sorted tiling is required before centroid-plus-radius bounds prune blocks.

## #13 · Finite-precision bound audit

Across **500,000** `(query, doc)` pairs: `iso_violations = 0`, `dir_violations = 0`.

## #14 · External retrieval generalization

`unavailable_offline` — `datasets` package and SciFact/NFCorpus corpora are not cached in this offline environment.

## #15 · Competitive forecasting (60 fresh seeds, 16 conditions)

Win counts: `periodic = 5`, `neutral = 3`, `decay = 3`, `half_blend = 3`, `hedge = 2`.

## #16 · Autonomous phase recovery (`hot_slow`, `t ≥ 600`)

| Regime | `periodic` | `hedge` | `fixed_share_hedge` (`γ=0.05`) |
|---|---:|---:|---:|
| `original` (stable) | **0.05692** | 0.07167 | 0.08453 |
| `reset` (`t=600` flip) | 0.57844 | 0.21154 | **0.19204** |

## #17 · Sparse & delayed feedback (`rare_fast`)

| Cell | Decay MSE | Neutral |
|---|---:|---:|
| `rate=0.10, short` | 0.3632 | **0.2500** |
| `rate=0.10, long` | 0.3370 | **0.2500** |
| `rate=0.25, short` | 0.3869 | **0.2500** |
| `rate=0.25, long` | 0.3935 | **0.2500** |

## #18 · Integrated shadow run

Combined accepted write (`doc0:v1`), crashed write (`doc1:v1`, `os._exit(73)` post-`mem.json`), and autonomous `reconcile_pending()`: **`reconciled = 1`**, **`version = 2`**, **`journal_records = 2`**, **`ok = True`**.
