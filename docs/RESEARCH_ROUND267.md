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

## Part 2 — Fixed `C=40` Heterogeneous Batched Serving & Cost Law (`#38–#40, #46`, `research_round267_part2_c40_batched_serving.py`)

- **Script:** `research_round267_part2_c40_batched_serving.py`
- **Results:** `runs_v3/research_round267_part2_c40_batched_serving/results.json` (`MANIFEST.sha256: OK`, `all_ok=true`, `elapsed_s=6.46`)
- **Heterogeneous per-query masks inside the SAME batches (`300` queries: `5` empty + `8` sparse-5 + `287` dense-80%, `100k × 384` FP32, independent CPU FP32 oracle):**

| Batch | Visited | Final batch | Wall (s) | Sustained QPS | Exact oracle | Disclosures |
|---:|---:|---:|---:|---:|---:|---:|
| `1` | `300` | `0` | `0.9328` | `321.6` | `300/300` | `0` |
| `8` | `300` | `4` | `0.0995` | `3,015.7` | `300/300` | `0` |
| `16` | `300` | `12` | `0.0511` | `5,870.1` | `300/300` | `0` |
| `32` | `300` | `12` | `0.0262` | `11,452.9` | `300/300` | `0` |
| **`64`** | **`300`** | **`44`** | **`0.0143`** | **`21,028.0` (`65.4×`)** | **`300/300`** | **`0`** |

- **Candidate-expansion cost law (`#46`):** `t_rerank(C) = 0.00432 ms + 0.2816 µs × C` (`C=10: 0.0076 ms`, `C=20: 0.0105 ms`, `C=40: 0.0152 ms`, `C=80: 0.0256 ms`, `C=160: 0.0500 ms`).

## Open Gates
- Independent native Windows verification of `round267_worker.py` (`be773fc`) and Round 267 Part 2.
- Prospective `1,804`-query confirmation (`#34`) if targeting `0.166%` composite upper bound.
- Autonomous permanent writes and shared production serving remain in **shadow mode**.
