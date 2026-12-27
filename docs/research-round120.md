# Research Round 120 — 32-Worker Contention Stress Test & Clustered Block Pruning Geometry

Standalone follow-ups to Round 119 items **#5** and **#11–#12** against parent `dade15c07d43772dcb5ea837a4f14c527f496211`.

## Summary

- **Script:** `research_round120.py` (`OPENBLAS_NUM_THREADS=2`, `2.61s`).
- **Artifact:** `runs_v3/research_round120/results.json` (`SHA-256: 5b6fb4c9c6a8d3dfbcc643374bf84725fad61c4439f363d3f3fb1dd8401dfd28`).

## 1 · 32-Worker Contention Stress Test (`#5` follow-up)

| Workload | Concurrent OS workers | Index version / Pubs | Stale rejected | Strictly monotone | Wall ms | Worker p95 ms |
|---|---:|---:|---:|---|---:|---:|
| Disjoint rows `0..31` | 32 | **32** (`jnl=32`) | 0 | — | 1,122.8 | 513.0 |
| Hot row `0`, shuffled `1..32` | 32 | **3** (`vids=[1, 26, 32]`) | **29** | **`True`** | 796.9 | — |

All 32 concurrent disjoint writers survived at distinct versions `1..32` with zero lost keys. Under 32-way hot-row contention, only strictly monotone revisions `[1, 26, 32]` published and all 29 obsolete revisions returned `stale_rejected`.

## 2 · Clustered Geometric Block Pruning (`#11–#12` follow-up, `N = 10,000, d = 384`)

| Spread | Mode | Tiles | Skip fraction | FP32 agree | Batch ms | BLAS exact ms |
|---:|---|---:|---:|---:|---:|---:|
| 0.10 | `unclustered` | 64 | `0.000` | 100/100 | 112.01 | 7.85 |
| 0.10 | `clustered` | 64 | `0.000` | 100/100 | 106.85 | 7.85 |
| 0.25 | `unclustered` | 64 | `0.000` | 100/100 | 116.17 | 7.06 |
| 0.25 | `clustered` | 64 | `0.000` | 100/100 | 119.49 | 7.06 |

**Geometric finding:** Adding Gaussian spread `σ = 0.10` in `d = 384` adds norm `σ√d ≈ 1.96`, exceeding the unit centroid norm `1.0` after renormalization. Consequently, even clustered Euclidean centroid-plus-radius tile bounds remain loose (`skip = 0.000`). Lower-dimensional/subspace bounds or directional per-vector bounds (Round 118 Q4) are required for effective pruning in high dimensions.
