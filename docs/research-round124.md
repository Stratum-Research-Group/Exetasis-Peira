# Research Round 124 — Unified Resumable Verifier, Missing-Direction Guard, Transactional Cache, and First-Tile Cached Crossover

Addresses Critical items **#1–#3** and High items **#5–#6** from review commit `22d662945ac584ce8077ac9574545fdfb20335b0` against parent `6ced645505355877c9ee051289bcfa37cb260a05`.

## Summary

- **Code changes (`manifold_v2.py`):** Added optional `state` / `return_state` directly into `verify_probe_only_interval_bound(...)` so **one single source of truth** enforces finiteness, zero-norm, rank, DOF, coverage, and resumable interval state (preserving 4-tuple return compatibility when `return_state=False`).
- **Regression test (`test_manifold_v2.py`):** Added exact $W_\pm = 0.8I \pm e_4 e_1^T$ missing-direction test (`defer`) + covered control (`accept` across 2 cap-1 resumable calls).
- **Unit tests:** `56/56 OK` (`test_manifold_v1.py` + `test_manifold_v2.py`, run with `OPENBLAS_NUM_THREADS=2`).
- **Script:** `research_round124.py` (`OPENBLAS_NUM_THREADS=2`, `3.84s`).
- **Artifact:** `runs_v3/research_round124/results.json` (`SHA-256: f8ba21dbc7273dffa29e3e0421154cb099f57f6660f3b96b42d424d0827a60d5`).

## #1–#3 · Critical · Unified fault & identifiability matrix (`_worker_v124`)

All six scenarios ran in isolated fresh OS subprocesses against one unified worker combining single-owner binding, ordered pending-decision draining, shared `manifold_v2` verification, and single-transaction SQLite `iv_states` cache persistence:

| Scenario | Expected outcome | Result |
|---|---|---|
| `before_memory` | Crash before `mem.json` replace + retry restores `mem=0.30, idx=0.30, journal=[1]` | **`ok = True`** |
| `after_memory` | Crash after `v1` memory + `v2` arrives + retry `v1` drains in order: `mem=0.51, idx=0.51, journal=[1, 2]` | **`ok = True`** |
| `foreign` | Session `B` rejected with `PermissionError` before mutation | **`ok = True`** |
| `cache_gap` | Atomic SQLite decision + interval cache resumes `cap=1 → cap=1` (`unique_evals=2`, `accept`) | **`ok = True`** |
| `missing_direction` | $W_\pm = 0.8I \pm e_4 e_1^T$ on $x = e_1 + e_4$ **defers** (0 publications) | **`ok = True`** |
| `covered_control` | Covered query $x = e_1$ **accepts** | **`ok = True`** |

## #5 & #6 · High · Fine computational crossover with first-tile caching (`0.70–0.79`)

10 seeds/cell, `384D`, `64 × 64` clusters, **100% exact winner agreement**:

| `r = s` | Tiles skipped | Cached online (ms) | Exhaustive BLAS (ms) | Online faster |
|---:|---:|---:|---:|---|
| `0.700` | `97.9%` | **`1.05`** | `2.14` | **`True`** |
| `0.710` | `97.2%` | **`0.94`** | `1.87` | **`True`** |
| `0.720` | `96.0%` | **`1.19`** | `2.06` | **`True`** |
| `0.730` | `93.8%` | **`1.45`** | `2.00` | **`True`** |
| **`0.740`** | **`90.7%`** | **`1.86`** | `1.93` | **`True`** |
| **`0.750`** | **`86.1%`** | `2.61` | **`1.94`** | `False` |
| `0.760` | `80.0%` | `4.60` | **`1.95`** | `False` |
| `0.770` | `72.5%` | `4.99` | **`1.94`** | `False` |
| `0.780` | `64.1%` | `5.97` | **`1.94`** | `False` |
| `0.790` | `55.0%` | `7.34` | **`1.97`** | `False` |

Caching the first tile's exact scores shifts the local computational crossover to **`r = s ∈ [0.740, 0.750]`** (**`~88–90%`** skippable tiles).

## Open Round 124 items

Items **#4** (10k null sessions through `_worker_v124`), **#7** (adaptive INT4 rerank on 100k with cold reads & whole-process peak), and **#8** (full lifecycle with 100 later writes, readers, and delayed corrections) remain open.
