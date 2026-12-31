# Research Round 267

- **Review baseline:** `3df2d24` (independent native Windows review of `ffd80e1`).
- **Prior workers (all untouched):** `round241_worker.py` through `round264_worker.py` (`699ff93ca7cba6fa4ca0f7c6424be64380728b7b63312a8858b39fe527c24e94`).
- **New versioned worker:** `round267_worker.py` (`sha256=ad2d3d9e1f57f37ef9e666863fd1f1133c636b97549d49d032907fdd8e528607`).

## Statistical Correction Acknowledged (from Review `3df2d24`)

- Round 266 Part 1 (`ffd80e1`) evaluated `all-MiniLM-L6-v2`, `BAAI/bge-small-en-v1.5`, and `intfloat/e5-small-v2` on the **same `600` distinct queries** (`test640..test1239`).
- Accurate framing: **`1,800` encoder-query observations across `600` distinct queries** (`0` misses).
- Composite one-sided 95% upper bound on *any* encoder failing across `600` independent queries is **`0.4980%`** (NOT `0.1663%`; reaching `0.1663%` requires `1,804` independent queries with zero failures).

## Phase A & B — Both Remaining P0 Findings from Review `3df2d24` Fixed (`#1–#8, #11–#18`)

- **Script:** `research_round267_phaseA_fixes.py`
- **Results:** `runs_v3/research_round267_phaseA_fixes/results.json` (`MANIFEST.sha256: OK`, `all_ok=true`, `elapsed_s=0.085`)
- **Verified fixes:**
  1. **Authoritative checkpoint dimension enforcement (`#1–#8`):** reads committed `dim` directly from `ck_p` (`Y.shape[1]` / `X_mig.shape[1]`) without full-matrix FP64 copy. Rejects `wrong_X_width_unchanged_Y`, `wrong_matching_XY_width`, and `row_count_mismatch` pre-entry (`mutated=False`, `requires_recovery=False`, pending state untouched); subsequent valid write `p1` commits immediately.
  2. **Complete bidirectional authoritative ledger reconciliation (`#11–#18`):** `detect_stranded_generation_v267(stg_p, ck_p)` runs inside a single consistent read transaction. Baseline clean store passes; catches **`7/7` negative controls**:
     - `matching_null_entries` (`invalid_ledger_entry_schema`)
     - `matching_bad_ckpt_digest` (`terminal_ckpt_digest_mismatch`)
     - `orphan_extra_entries` (`bidirectional_key_mismatch`)
     - `deleted_committed_proposal` (`bidirectional_key_mismatch`)
     - `missing_op_ledger` (`missing_op_ledger_json`)
     - `missing_receipt_ledger` (`missing_op_receipt_ledger_json`)
     - `tampered_receipt_content` (`receipt_content_mismatch`)

## Open Gates
- Independent native Windows verification of `round267_worker.py`.
- Remaining Round 267 research items (e.g., prospective `1,804`-query three-encoder confirmation `#34`, BGE `C=20` exact discrepancy replay `#21`, actual `1M` RAM/`mmap` storage benchmark `#41`).
- Autonomous permanent writes and shared production serving remain in **shadow mode**.
