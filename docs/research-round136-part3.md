# Research Round 136 (Part 3) — 10,000 Unselected Randomized Interrupted Evidence Sessions (`round136_worker.py`)

Closes the final Round 136 item (**#4**) from review commit `1efd399` against parent `ba01f1390ffbdc245af7f2dd6ff81e67a08759c0`.

## Summary

- **Worker:** `round136_worker.py` (`worker_sha256`: `08449a3090e8e03a5681b62f91e2d8c12ad591e61a7ddfe505a824735f33d3c3`).
- **Script:** `research_round136_part3.py` (`OPENBLAS_NUM_THREADS=2`, `206.95s`, `script_sha256`: `5eba02b5ce4e387215a243ca6a294a7c93b3b2ee7dcbc5bc61ff22d1b51e806c`).
- **Artifact:** `runs_v3/research_round136_part3/results.json` (`SHA-256: 4e32103247b02d3d49c51ddade0562e8cb36a00c4a54d17eb0e609919cdeb3cf`, `MANIFEST.sha256`: `results.json: OK`).

## #4 · High · 10,000 unselected randomized sessions

Randomized batch arrival permutations (delaying lower-numbered IDs), `8 → 16 → 32` incremental looks, duplicate retries (every 5th session), skipped revisions (every 3rd session), and competing independent `fact 1` writes (every 20th session):

- `sessions`: **`10,000`**
- **`total_records`: `10,594`**
- **`strict_improvements`:** **`10,000 / 10,000`**
- `breakeven`: **`93`**
- **`strict_harm`:** **`1 / 10,000`**
- `defers`: **`1,382`**
- `non_imp_sessions`: **`94 / 10,000`** (`0.94%`, **`one_sided_95_upper = 0.0111 <= 0.05`**)
- **`state_mismatches`:** **`0 / 10,000`**
- **`sql_mismatches`:** **`0 / 10,594`**
- `ok`: **`True`**

All 6 Round 136 items (`#1–#6`) are now pushed and ready for the reviewer's Windows verification round.
