# Research Round 121 — Ordered Recovery Before New Writes, Resumable Deferral, and Universal Geometric Pruning Transition

Addresses Critical items **#1, #2, #4** and High item **#6** from review commit `c3633da44969ae5ec54539b9d65a3c21f1624cb` against parent `ea61ee2514e33a174e3684a66d6ec399d4ca8cc1`.

## Summary

- **Script:** `research_round121.py` (`OPENBLAS_NUM_THREADS=2`, `7.09s`).
- **Artifact:** `runs_v3/research_round121/results.json` (`SHA-256: eca3830244974d2deeab1cb0c596f4d92110da7bc4bc40cd63d99ee667a68e7a`).

## #1 & #2 · Critical · Ordered recovery before subsequent writes

Inside `_worker_v121`, immediately after acquiring the cross-process transaction lock, `_drain_pending_locked(...)` finishes all pending accepted decisions **before** verifying or committing any new request. `_apply_decision_locked` also guards index publication against stale `vid <= max_pub_vid`.

| Schedule | `memory[0,0]` | `index[0,0]` | Journal `vids` | Reservations | Match |
|---|---:|---:|---|---:|---|
| `recover_first` | **`0.51`** | **`0.51`** | **`[1, 2]`** | 2 | `True` |
| `writer_first` | **`0.51`** | **`0.51`** | **`[1, 2]`** | 2 | `True` |

## #4 · Critical · Resumable deferred verification inside the durable worker

Retrying `doc:def` at `max_evals = 1 → 1000` reuses the single ledger reservation without double-spending:

- First call (`max_evals=1`): **`defer`** (`res = 1`)
- Resumed call (`max_evals=1000`): **`accept`** (`res = 1`, `version = 1`, `ok = True`)

## #6 · High · Universal geometric pruning transition (`σ√d`)

10 seeds per cell, `N = 4,096`, `k = 64` clusters (`64` docs/tile), spherical-cap upper bound skippable tile fraction:

| `d` | `σ√d = 0.4` | `σ√d = 0.6` | **`σ√d = 0.8`** | `σ√d = 1.0` | `σ√d = 1.2` |
|---:|---:|---:|---:|---:|---:|
| `64` | **`0.984`** | **`0.974`** | **`0.502`** | `0.044` | `0.001` |
| `128` | **`0.984`** | **`0.984`** | **`0.502`** | `0.008` | `0.000` |
| `384` | **`0.984`** | **`0.984`** | **`0.465`** | `0.000` | `0.000` |
| `768` | **`0.984`** | **`0.984`** | **`0.429`** | `0.000` | `0.000` |

Across a `12×` span in ambient dimension (`64 → 768`), the skippable-tile transition collapses universally onto **`σ√d ≈ 0.8`**: below `0.6`, **98.4% (63/64)** of tiles are skippable; above `1.0`, effectively **0%** are skippable.

## Open Round 121 items

Items **#3** (Windows-portable lock backoff + 30 paired rounds), **#5** (10,000-session cumulative null risk), **#7** (100k retrieval economics), **#8** (SciFact/NFCorpus offline-blocked), **#9** (full sparse forecasting), and **#10** (end-to-end lifecycle shadow replay) remain open.
