# Research Round 122 — Single-Owner Store Binding, Stale-Defer Guard, Original-Version Replay, Persisted Interval Resumption, and 2D Pruning Crossover

Addresses Critical items **#1–#4** and High item **#7** from review commit `309b15f537762c2d8152ea523a85dd3806c58bd0` against parent `37c6e9e9ec273f559dc6b899b23301cb4e9396e4`.

## Summary

- **Script:** `research_round122.py` (`OPENBLAS_NUM_THREADS=2`, `6.47s`).
- **Artifact:** `runs_v3/research_round122/results.json` (`SHA-256: 505aa073bd2e55e3dab9fa5789343469abfd442ec30eb7330e73c8a3c539dc2f`).

## #1–#4 · Critical · Recovery & Replay Integrity

| Check | Result | Verification |
|---|---|---|
| **#1 Single-owner store binding** | Session `B` rejected with `PermissionError` before mutation | `A` recovers cleanly: `mem = 0.30`, `idx = 0.30`, `journal = [1]` |
| **#2 Stale-defer guard** | `defer v1 → accept v2 → resume v1` returns **`stale_rejected`** | Zero phantom journal rows (`journal = [2]`) |
| **#3 Original committed version on replay** | `commit v1 → commit v2 → retry v1` returns **`version = 1`** | Does not report current store version `2` |
| **#4 Persisted interval resumption (sample 345)** | Caps `1 / 32 / 64` execute `325 / 11 / 6` chunks | **`325`** unique evaluations, **0** repeats, **`accept`** |

## #7 · High · 2D `(r, s)` Validation of $r^2(1 + s^2) = 1$

10 seeds/cell, `d = 384`, `k = 64` tiles × `64` docs/tile. Spherical-cap skippable fraction:

| Document noise `r` | `s = 0.00` | `s = 0.50` | `s = 0.786` | `s = 1.00` | `s = 1.50` |
|---:|---:|---:|---:|---:|---:|
| `0.500` | `0.984` | `0.984` | `0.984` | `0.984` | **`0.860`** |
| `0.700` | `0.984` | `0.984` | `0.952` | **`0.645`** | `0.024` |
| `0.786` | `0.984` | `0.974` | **`0.594`** | `0.147` | `0.001` |
| `0.900` | `0.964` | **`0.533`** | `0.046` | `0.002` | `0.000` |
| `1.100` | **`0.053`** | `0.001` | `0.000` | `0.000` | `0.000` |

Every point along the predicted contour $r^2(1 + s^2) = 1$ (`(0.700, 1.000) → 0.98`, `(0.786, 0.786) → 1.00`, `(0.900, 0.500) → 1.01`) falls squarely inside the `0.53–0.65` transition zone.
