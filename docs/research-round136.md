# Research Round 136 (Part 1) — Post-Drain Base Reload, Legacy Memory Repair, and Pre-Reservation Dimension/FP32 Validation

Addresses Critical items **#1, #2, #3** from review commit `1efd399` against parent `789ae9f2a36e925d37682708ce87d0d5b9b3cb8c`.

## Summary

- **Worker:** `round136_worker.py` (`worker_sha256`: `08449a3090e8e03a5681b62f91e2d8c12ad591e61a7ddfe505a824735f33d3c3`).
- **Verification script:** `research_round136.py` (`OPENBLAS_NUM_THREADS=2`, `28.72s`, `script_sha256`: `7733d060fb3de1a4373dc76cd4f98ee54f1d266d9103f58aec7d7f2de1bbfd7b`).
- **Artifact:** `runs_v3/research_round136/results.json` (`SHA-256: 988e4692a754f62661222c538597a3644fa66b2f6eb39b7dc4528a3540dbf73f`, `MANIFEST.sha256`: `results.json: OK`).

## Fixes in `round136_worker.py`

1. **Reload authoritative memory AFTER recovery (`#1`):** `mv_now` and `st_now` are loaded **after** `_drain_pending_owned_v136`, ensuring a successor writer (`B: +0.20` expecting `rev 1`) always builds its target from the drained post-recovery base (`0.30 + 0.20 = 0.50`, never `0.20`).
2. **Repair uncommitted legacy corruption (`#2`):** When quarantining a malformed stranded intent (`fact_id < 0`, `empty prop_id`), `_drain_pending_owned_v136` restores the affected memory row from the last committed checkpoint snapshot and records `status = 'invalid_quarantined_repaired'`.
3. **Validate dimensions & FP32 range before reservation (`#3`):** Validates `delta_arr.shape[0] == mv_now.mem.shape[1] == st_now._Y.shape[1]` and finite FP32 target cast **before** calling `led.reserve(...)`.

## Verification results

- **`#1` Same-fact 120 confirmed crashes (`A: +0.30` crashes `73`, `B: +0.20` drains `A` first):**
  - `after_stage_saved`: **`30/30`** (`0.50` verified)
  - `after_mem_replace`: **`30/30`** (`0.50` verified)
  - `after_idx_save`: **`30/30`** (`0.50` verified)
  - `after_journal`: **`30/30`** (`0.50` verified)
  - **`total_actual_crashes = 120/120`**, **`ok = True`**.
- **`#2` Legacy corrupted memory repair:** `legacy_neg_fid` and `legacy_empty_pid` both repaired (`repaired_row_val = 0.0`, `status = 'invalid_quarantined_repaired'`, `fact1_val = 0.30`, **`ok = True`**).
- **`#3` Dimension & FP32 overflow before reserve:** `delta_width_mismatch` and `fp32_overflow_target` both raised `ValueError` with `spent_before = 0.0`, and the next valid request received the **first** allowance (`0.025`) (**`ok = True`**).

## Remaining Round 136 items

- `#4` High: 10,000 randomized interrupted evidence sessions.
- `#5` High: Equal-RAM packed INT4 vs predecode vs direct FP32 (`>= 1,000` held-out queries).
- `#6` High: Cross `σ ∈ {0.04, 0.08, 0.12, 0.15}` × `k ∈ {128, 512, 1000}` on `btrfs` decoding returned bytes and reranking end-to-end.
