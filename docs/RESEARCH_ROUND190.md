# Research Round 190 — Full Response Oracle, Strict Mask Validation, Interval-Merged Memory Audit, and 20/40/80% Distinct-Centroid Validation

**Parent repo commit:** `174ae84a6ed82768ca8282cd6588b3809f216a3a`  
**Worker:** `round190_worker.py` (`validate_live_response_v190`, `select_protected_score_merged_v190`, `unique_backing_bytes_v190`)

## Critical Fixes (`research_round190.py`)
- **`#1` Full response oracle (`validate_live_response_v190`):** requires exact `exp_comb` AND exact `exp_revs`, catching all reported bypasses:
  - wrong revision values → **rejected**
  - reordered IDs after winner → **rejected**
  - truncated results → **rejected**
  - unexpected ID → **rejected**
  - duplicate ID → **rejected**
  - clean response → **accepted**
- **`#2` Strict mask validation (`select_protected_score_merged_v190`):**
  - 1-element mask broadcast → **raises `ValueError`**
  - `NaN` / float mask → **raises `ValueError`** (never coerces `NaN` to `True`)
  - non-1D mask → **raises `ValueError`**
  - non-binary integer mask → **raises `ValueError`**
  - valid sparse masks (`0, 3, 9, 10` eligible) → exact `0, 3, 9, 10` returned with `0` ineligible IDs
- **`#3` Raw-pointer interval-merged physical-memory audit (`unique_backing_bytes_v190`):** merges overlapping C memory intervals `[arr.ctypes.data, arr.ctypes.data + arr.nbytes)` across ALL direct attributes, nested containers, and `__slots__`:
  - direct array (`64 B`) + two overlapping shared-buffer views (`[0,64)` and `[32,96)`) → exact **`160 B / 160 B`**
  - `AuthBoundCompactCacheV186(max_bytes=1)` → **`0 B`**

## Projection-Specific Distinct Multi-Centroid Validation (`20% / 40% / 80%`)
Three distinct unit centroids `(c_1, c_2, c_3)` in `R^384`, `[(30k, 0.72), (15k, 0.88), (5k, 0.93)]`, `s=0.62`, `k=3`, `400` GPU trials each. **`MAE = 0.0092` (`< 1.0%`)**:

| Target Predicted Survival | Solved `γ` | GPU Empirical | Abs Error |
| ---: | ---: | ---: | ---: |
| `0.20` | `0.994613` | `0.1850` | `0.0150` |
| `0.40` | `0.992145` | **`0.4025`** | **`0.0025`** |
| `0.80` | `0.986902` | **`0.7900`** | **`0.0100`** |

## Artifact Checksums
- `runs_v3/research_round190/results.json`: `7459df3b0d5fefa5b7228d462b554e7db24ac1c98f89442cd3cb51b8b1c21033`

## Status
All three Round 190 engineering fixes and the 20/40/80% distinct-centroid validation are complete and manifest-verified. Keep autonomous permanent writes and shared production serving in shadow mode pending independent review of Round 190.
