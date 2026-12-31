# Research Round 264

- **Review baseline:** `9866f1d` (independent native Windows review of `957c6ff`).
- **Prior workers (all untouched):** `round241_worker.py` through `round263_worker.py` (`fc722ef6fd2f2853ee7cbe9c6f202ec62df3ac87c73b1d3a25dd821821e8fddc`).
- **New versioned worker:** `round264_worker.py` (`sha256=699ff93ca7cba6fa4ca0f7c6424be64380728b7b63312a8858b39fe527c24e94`).

## Phase A & B — All 5 Defects from Windows Review `9866f1d` Fixed (`#1–#8, #11–#14, #16–#17`)

- **Script:** `research_round264_phaseA_fixes.py`
- **Results:** `runs_v3/research_round264_phaseA_fixes/results.json` (`MANIFEST.sha256: OK`, `all_ok=true`, `elapsed_s=0.123`)
- **Verified fixes:**
  1. **Authoritative dimension validation (`#1–#4`):** `delta_len_1`, `delta_len_3`, `xq_len_1`, and `xq_len_5` are ALL rejected pre-entry (`invalid_vector_dimension_*`, `mutated=False`, `requires_recovery=False`, pending state untouched); subsequent valid write `p1` commits immediately (`subsequent_valid_write_ok=True`).
  2. **Authoritative stranded-generation detector (`#11–#14`):** `detect_stranded_generation_v264` reads real `stg.db:store_meta` `op_ledger_json` & `op_receipt_ledger_json` and reconciles against `proposals WHERE status='committed'`. Passes baseline; catches missing op ledger, missing receipt ledger, both missing, AND tampered receipt content with valid key.
  3. **Malformed / empty stored `target_json` (`#7–#8`):** `""`, `"   "`, and `"{bad"` all return structured `reason="malformed_proposal_record"` (no unhandled `JSONDecodeError`).
  4. **SQLite connection-shortcut cursor clamping (`#16–#17`):** `_LexerZeroBusyConnV264` routes `execute`, `executemany`, and `executescript` through `self.cursor(_LexerZeroBusyCursorV264)`. Verified `0 ms` busy timeout on all 3 shortcut-returned cursors; unrelated connection stays `3000 ms`.
  5. **Exact IEEE-754 byte identity (`#5–#6`):** `_exact_f64_equal` compares `shape`, `dtype`, and `tobytes()` (distinguishing `+0.0` vs `-0.0`).

## Part 2 — Full-Coverage Timed Validation, Boundary Ties & Symmetrical Retry Crossover (`#21–#23, #27, #30–#32`, `research_round264_part2_batchCD_gpu_validation.py`)

- **Script:** `research_round264_part2_batchCD_gpu_validation.py`
- **Results:** `runs_v3/research_round264_part2_batchCD_gpu_validation/results.json` (`MANIFEST.sha256: OK`, `all_ok=true`, `elapsed_s=4.98`)
- **Full-coverage timed validation (`#21–#23, #30`, `300` queries, `100k × 384` FP32, matched mask, incomplete final batch included):**
  - `B=16` (last batch `12`): `300/300` visited, **`300/300` exact ordered matches**, `20,002.0 QPS`
  - `B=32` (last batch `12`): `300/300` visited, **`300/300` exact ordered matches**, `38,511.3 QPS`
  - `B=64` (last batch `44`): `300/300` visited, **`300/300` exact ordered matches**, `60,139.4 QPS` (pipelined without per-batch sync)
- **Boundary tie crossing ranks 10 & 20 (`#27`):** `25`-way exact tie with shuffled global IDs → expanded `30` candidates, `exact_oracle_match=True`.
- **Symmetrical warmed retry crossover (`#31–#32`, `B=32`, `30` randomized paired trials):**
  - Reverses Round 263 Part 4's cold-launch artifact: once both paths are warmed equally, **selective retry wins across `k=1..16`** (`k=1`: `0.465 vs 0.786 ms`; `k=8`: `0.510 vs 0.792 ms`; `k=16`: `0.717 vs 0.790 ms`; `k=32`: `1.004 vs 1.026 ms`).

## Part 3 — Fresh 600-Query 1M NQ Confirmation, Depth Sweep & Full-Coverage Batched Validation (`#21–#22, #41–#43`, `research_round264_part3_1m_fresh_600q.py`)

- **Script:** `research_round264_part3_1m_fresh_600q.py`
- **Results:** `runs_v3/research_round264_part3_1m_fresh_600q/results.json` (`MANIFEST.sha256: OK`, `all_ok=true`, `encode_s=625.82`, `elapsed_s=728.30`)
- **Overlap audit (`#41`):** `test640..test1239` (**`600` strictly non-overlapping fresh real queries**, `overlap_duplicates_skipped=0`) against `1,000,000` distinct real BEIR `nq` passages (`all-MiniLM-L6-v2`, 384-d):

| Arm | Exact ordered | Misses | Set omissions | Order-only | Recall@10 % | 95% upper miss bound |
|---|---:|---:|---:|---:|---:|---:|
| `fp16_raw` | `506/600` (`84.33%`) | `94` | `15` | `79` | `99.7500%` | `18.3159%` |
| `c10_orig_fp32_rerank` | `599/600` (`99.83%`) | `1` | `0` | `1` | `100.0000%` | `0.7882%` |
| **`c20_orig_fp32_rerank`** | **`600/600` (`100.00%`)** | **`0`** | **`0`** | **`0`** | **`100.0000%`** | **`0.4980%`** |
| `c40_orig_fp32_rerank` | `600/600` (`100.00%`) | `0` | `0` | `0` | `100.0000%` | `0.4980%` |
| `c80_orig_fp32_rerank` | `600/600` (`100.00%`) | `0` | `0` | `0` | `100.0000%` | `0.4980%` |

- **`C=20` is confirmed minimal-optimal depth:** `C=10` had `1` miss; `C=20/40/80` all achieved **`600/600` (`0.4980%` `< 0.5%` one-sided 95% upper bound)**.
- **Combined across all 3 disjoint slices (`[0:320]` + `[320:640]` + `[640:1240]` = `1,240` queries):** **`1,240/1,240` (`100.00%`, `0` misses, one-sided 95% upper bound `0.2413%` `< 0.25%`)**.
- **Full-coverage batched `B=64` (incl. incomplete final batch `24`):** `600/600` visited, **`600/600` exact ordered matches**, **`12,612.8 QPS` sustained wall-clock** (`0.048 s`).

## Open Gates
- Independent native Windows verification of `round264_worker.py` (`1a92a2f`) and Round 264 Parts 2–3.
- Autonomous permanent writes and shared production serving remain in **shadow mode**.
