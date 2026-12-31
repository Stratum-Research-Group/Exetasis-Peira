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

## Part 3 — Remaining Batch A & B Items (`#9–#10, #15–#17, #19–#20`, `research_round267_part3_batchAB_remaining.py`)

- **Commit:** `2be8f3d` (`MANIFEST.sha256: OK`, `all_ok=true`, `elapsed_s=0.18`)
- Signed zeros (`+0.0` vs `-0.0`) & `nextafter` deltas distinguished by exact `tobytes()` identity; contiguous `[1, 2, 3]` history & ownership parity; `109` concurrent snapshots with `0` exceptions; mutation-free 2nd recovery pass after `OSError(28)`.

## Part 4 — Batch C Numerical Mathematics (`#23–#30`, `research_round267_part4_batchC_numerical_math.py`)

- **Commit:** `d76b976` (`MANIFEST.sha256: OK`, `all_ok=true`, `elapsed_s=11.48`)
- `cpu_fp32_vs_fp64 = 128/128`, `gpu_fp32_vs_fp64 = 128/128`, `cpu_fp32_vs_gpu_fp32 = 128/128`; `4/4` factorial `{single, batched} × {fixed_20, expanded_20}` = `128/128` vs FP64; `128/128` permutation invariance; `effective_expanded_c20` mean `20.08` (`min=20, max=21`); full BLAS/CUDA/TF32 metadata recorded (`torch=2.15.0+cu132`, `matmul_allow_tf32=False`, `cudnn_allow_tf32=True`).

## Part 5 — Batch E Physical 1M Storage Economics & Scorecard (`#41–#45, #48–#50`, `research_round267_part5_batchE_economics.py`)

- **Commit:** `2888dd5` (`MANIFEST.sha256: OK`, `all_ok=true`, `elapsed_s=10.56`)
- Actual physical `1,000,000 × 384` FP32 (`1,536.0 MB`): RAM `p50=0.0173 ms` (`p99=0.0276 ms`) vs `mmap` `p50=0.1444 ms` (`p99=0.2691 ms`, first-touch `0.2363 ms`), paired diff **`+0.1328 ms` (95% CI `[+0.1274, +0.1382] ms`)**, `128/128` parity, `peak_rss=2,301.2 MB`, `82` major page faults.
- Queue-inclusive `C=40` GPU: `B=32` `12,208.7 QPS` (`e2e p99=2.791 ms`), `B=64` **`23,981.3 QPS` (`e2e p99=2.742 ms`)**.

## Part 6 — Prospective `1,804`-Query Frozen `C=40` Confirmation (`#31–#34`, `research_round267_part6_prospective_1804q.py`)

- **Script:** `research_round267_part6_prospective_1804q.py`
- **Results:** `runs_v3/research_round267_part6_prospective_1804q/results.json` (`MANIFEST.sha256: OK`, `all_ok=true`, `encode_s=1202.57`, `elapsed_s=1563.33`)
- **Population manifest (`#32`):** `test1240..test3043` (**`1,804` strictly independent fresh queries**, `overlap_duplicates_skipped=0`, `query_list_sha256=33b7d36cc2c33b66f70cc487d80bc80fe57f7152db81fc7afb59645830561176`) on `1,000,000` distinct real BEIR `nq` passages (`all-MiniLM-L6-v2`):
  - `fp16_raw`: `1,551/1,804` (`253` misses, `55` set omissions, `U_95 = 15.4402%`).
  - **`c40_orig_fp32_rerank`:** **`1,804/1,804` (`100.00%`, `0` misses, `0` set omissions, `0` order-only, `U_95 = 0.1659%` `< 0.1663%` target)**.
- **Combined across all 4 disjoint MiniLM slices (`[0:3044]`):** **`3,044/3,044` (`0` misses, `U_95 = 0.0984%` `< 0.1%`)**.

## Part 7 — Paired `BAAI/bge-small-en-v1.5` `1,804`-Query Confirmation (`#35`, `research_round267_part7_bge_1804q.py`)

- **Script:** `research_round267_part7_bge_1804q.py`
- **Results:** `runs_v3/research_round267_part7_bge_1804q/results.json` (`MANIFEST.sha256: OK`, **honest `all_ok=false` preserved**, `encode_s=2386.61`, `elapsed_s=2715.32`)
- **Exact paired query manifest match:** `paired_query_list_sha256_matches_part6=True` (`test1240..test3043`, `1,804` queries on `1,000,000` distinct real BEIR `nq` passages):
  - `fp16_raw`: `1,356/1,804` (`448` misses, `90` set omissions, `U_95 = 26.5643%`).
  - **`c40_orig_fp32_rerank`:** **`1,803/1,804` (`99.945%`, `1` order-only miss: `test2896`, `0` set omissions, `U_95 = 0.2627%`)**.
- **Paired MiniLM–BGE composite (`test1240..test3043`):** `1,803/1,804` (`1` order-only miss on `BGE-small` `test2896`, `0` misses on `MiniLM`, `0` set omissions on either encoder).

## Open Gates
- Independent native Windows verification of `round267_worker.py` (`be773fc`) and Round 267 Parts 2–7.
- Autonomous permanent writes and shared production serving remain in **shadow mode**.
