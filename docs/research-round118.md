# Research Round 118 — Cross-Process Serialized Writers, Integrated Pipeline, Two-Sided Interval Bound, Directional INT4 Shortlist, and Adaptive Periodic Mixture

Addresses review commit `027074e381cf3ad769ce2568a0cb6363f34e7917` against parent `1aa73c39b7ad7f467ccc49e2448dd4f936825585`.

## Summary

- **Code changes (`manifold_v2.py`):**
  - Added cross-process advisory file lock `_cross_process_file_lock` (`fcntl.flock` on POSIX, `msvcrt.locking` on Windows) and wrapped `ImmutableIndexStoreV2.save_checkpoint`.
  - Added `two_sided_bound: bool = False` to `verify_probe_only_interval_bound(...)` combining the left- and right-endpoint residual drift bounds.
- **Unit tests:** `54/54 OK` (`test_manifold_v1.py` + `test_manifold_v2.py`, run with `OPENBLAS_NUM_THREADS=2`).
- **Benchmark:** `OPENBLAS_NUM_THREADS=2 HF_HUB_OFFLINE=1 ~/clutch-venv/bin/python research_round118.py` (`11.00s`).
- **Artifact:** `runs_v3/research_round118/results.json` (`SHA-256: 97b544c2fd275022820573acd85e56980cee1b75dcccf5930a3558542fb32fc8`).

## Q1 · Critical · Cross-process serialized distinct writers

Two concurrent OS workers running `_integrated_worker` for distinct rows `0` and `1`:

- `index_version`: **`2`**
- `journal_versions`: **`[1, 2]`**
- `committed_keys`: **`['s118:doc0:v1', 's118:doc1:v1']`**
- `memory[0,0]` / `index[0,0]`: **`0.3` / `0.3`**
- `memory[1,1]` / `index[1,1]`: **`0.3` / `0.3`**
- `both_survived_distinct_versions`: **`True`**

## Q2 · Critical · Unified reserve → verify → commit → publish pipeline

| Request | `α` | Decision | Evals | Published |
|---|---:|---|---:|---|
| `d0:acc` | `0.02500` | `accept` | 2 | **`True`** (`ver=1`) |
| `d1:rej` | `0.00833` | `reject` | 1 | `False` |
| `d2:def` (`max_evals=1`) | `0.00417` | `defer` | 1 | `False` |

`journal_records = 1`, `index_version = 1`, `only_accept_published = True`.

## Q3 · High · Two-sided interval bound (`fresh_rotation_116300`, `β=0.19`, `max_evals=1000`)

| Variant | Accept / Reject / Defer | Total evals | p95 evals | Sample 345 evals | Wall (500 draws) |
|---|---:|---:|---:|---:|---:|
| Right-only | 82 / 418 / 0 | 2,934 | 28.0 | 335 | 194.9 ms |
| **Two-sided** | **82 / 418 / 0** | **2,746** | **25.0** | **325** | **169.4 ms** |

## Q4 · High · Directional INT4 shortlist error bound (`N = 567`, 160 queries/prefix)

| Prefix | Iso checks (mean / max) | Dir checks (mean / max) | FP32 agreement |
|---|---:|---:|---:|
| 30% | 1,127 (7.04 / 53) | **959 (5.99 / 45)** | **160/160** |
| 60% | 772 (4.83 / 29) | **602 (3.76 / 26)** | **160/160** |
| 90% | 763 (4.77 / 29) | **553 (3.46 / 26)** | **160/160** |

Total FP32 checks dropped from **2,662 → 2,114 (`20.6%` fewer)** with **480/480 (100%)** exact FP32 winner agreement.

## Q5 · High · Periodic hypothesis bank + causal adaptive Hedge mixture (60 streams/regime)

| Regime | `hot_slow` decay | `hot_slow` periodic | `hot_slow` Hedge | `hot_fast` decay | `hot_fast` periodic | `hot_fast` Hedge |
|---|---:|---:|---:|---:|---:|---:|
| `original` | 0.11883 | **0.06940** | 0.08369 | 0.28678 | **0.23814** | 0.26413 |
| `unseen` | 0.14183 | **0.09509** | 0.11837 | 0.23748 | **0.11036** | 0.14433 |
| `reset` | **0.14047** | 0.35447 | 0.15927 | 0.29666 | 0.35654 | **0.27570** |
| `irregular` | 0.11415 | 0.21518 | **0.11044** | 0.25155 | 0.33422 | **0.23608** |

Without any phase-reset labels, the causal Hedge mixture cuts the periodic model's `reset` MSE collapse from `0.35447 → 0.15927` (`hot_slow`) and beats decay on both `irregular` cells (`0.11044` vs `0.11415`, `0.23608` vs `0.25155`).
