# Research Round 94 — Apples-to-Apples Verification of Round 93 Fixes via `overnight.py` (`9a2f375`)

Ran the exact `overnight.py` benchmark from review commit `9a2f375` (`200` seeds, `600` disjoint calibration seeds) against **both** Round 92 (`1cdaf3c`) and Round 93 (`890fad4`):

- **Scripts:** [overnight.py](../overnight.py) (pinned to `1cdaf3c`), [overnight_r93.py](../overnight_r93.py) (pinned to `890fad4`)
- **Summaries:** [runs_v3/overnight_r92_check/summary.json](../runs_v3/overnight_r92_check/summary.json), [runs_v3/overnight_r93_check/summary.json](../runs_v3/overnight_r93_check/summary.json)

---

## Before / After — Bugs Eliminated by Round 93 (`890fad4`)

### 1. Learner Scale Stability (`‖x‖ = 2.0` > `√(2/0.9) ≈ 1.491`)

| Scale | R92 `median_peak` | R92 `median_late` | **R93 `median_peak`** | **R93 `median_late`** |
| ---: | ---: | ---: | ---: | ---: |
| `0.5` | `0.922174` | `0.100683` | **`0.924103`** | **`0.102807`** |
| `1.0` | `0.924104` | `0.102807` | **`0.924103`** | **`0.102807`** |
| **`2.0`** | **`3,212,836,096.0`** | **`44,905.52`** | **`0.924104` (`3.48B× ↓`)** | **`0.102807` (`436,794× ↓`)** |

Exact scale invariance restored to 6+ significant digits.

### 2. Version-History Ledger Size (`4` Facts, `100,000` Rejected Decisions)

| Decisions | R92 serialized bytes (`seen_commit_ids`) | **R93 serialized bytes (`seen_commit_ids`)** | Stale accept blocked? |
| ---: | ---: | ---: | :---: |
| `1,000` | `8,253 B` (`1,000`) | **`364 B`** (`0`) | `True` (`False` returned) |
| `10,000` | `89,257 B` (`10,000`) | **`368 B`** (`0`) | `True` (`False` returned) |
| **`100,000`** | **`989,261 B` (`100,000`)** | **`372 B` (`0`, `2,659× ↓`)** | `True` (`False` returned) |

---

## Remaining Open Research Items from `overnight.py` (Identical Across R92 & R93)
- **Repeated recall attempts (`accept_0.3`):** single-window `0.095` → `any16 = 0.695` across `16` overlapping windows (alpha-spending / sequential correction still open).
- **Two-axis detection (`axes_90`):** single-axis `0.975` → two-axis `0.000` (with `null_two = 0.980`).
- **Rare-knowledge protection:** `shared_common_rare = [0.2523, 0.2484]` vs **`local_common_rare = [0.2517, 0.0073]`** (`33.9× ↓` error on the rare fact).
- **Zero-residual scale guard (`guard`):** returns `1.890` down to `1e-6`, `0.0` at `1e-7` and `0.0` (consistent across both commits).
