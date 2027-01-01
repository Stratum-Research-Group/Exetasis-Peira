# Research Round 269

- **Review baseline:** `08480ce` (independent native Windows review of `cc7b74a`).
- **Prior workers (all untouched):** `round241_worker.py` through `round267_worker.py` (`ad2d3d9e1f57f37ef9e666863fd1f1133c636b97549d49d032907fdd8e528607`).
- **New versioned worker:** `round269_worker.py` (`sha256=59a3baea3488d7e203721a0e9401350e1434680dc280e0d09256c68216064c5d`).

## Phase A/B/C — Critical Checkpoint Admission, Historical Verifier & Genuine Concurrent Progress (`#1–#4, #7–#8, #11–#18, #21–#29`)

- **Script:** `research_round269_phaseA_fixes.py`
- **Results:** `runs_v3/research_round269_phaseA_fixes/results.json` (`MANIFEST.sha256: OK`, `all_ok=true`, `elapsed_s=0.359`)
- **Verified fixes:**
  1. **Committed checkpoint admission (`#1–#4, #7–#8`):** distinguishes initial publication from missing/truncated/corrupt committed checkpoints. Rejects missing (`committed_checkpoint_missing`) and truncated (`committed_checkpoint_digest_mismatch`) pre-entry with zero mutation; restoring allows immediate `p1` commit.
  2. **Historical durability & vanished-history verifier (`#11–#18`):** `detect_stranded_generation_v269(stg_p, ck_p)` requires physical `ck_p` and cross-checks `op_generation_bindings_json` keyed by `str(ckpt_version)`. Catches **`5/5` negative controls**:
     - `missing_physical_ckpt_arg` (`missing_physical_checkpoint_arg`)
     - `vanished_history` (`vanished_history_with_durable_generation`)
     - `duplicate_version_ownership` (`duplicate_version_ownership`)
     - `matching_bad_op_sha_vs_bindings` (`binding_op_sha_mismatch`)
     - `terminal_bad_digest` (`terminal_ckpt_digest_mismatch`)
  3. **Genuine concurrent progress (`#26–#29`):** generation-preserving retry commits **`6/6` writes** alongside **`53` concurrent verifier checks** (`46` consistent snapshots, `0` exceptions, `final_consistent=True`).
  4. **Explicit named-arg recovery & false-positive control (`#21–#25`):** rejects injected recovery failure and confirms mutation-free second pass.

## Part 2 — Genuine Open-Loop GPU Serving (`#41–#46, #50`, `research_round269_part2_openloop_serving.py`)

- **Script:** `research_round269_part2_openloop_serving.py`
- **Results:** `runs_v3/research_round269_part2_openloop_serving/results.json` (`MANIFEST.sha256: OK`, `all_ok=true`, `elapsed_s=3.90`)
- **Complete pipeline** (independently timestamped arrivals, real queue accumulation, `B_max=32`, GPU FP16 `C=40` + CPU original-FP32 reranking + `lexsort`, `100k × 384`):

| Offered QPS | Achieved QPS | `p50` (ms) | `p95` (ms) | `p99` (ms) | `p99.9` (ms) | Oracle |
|---:|---:|---:|---:|---:|---:|---:|
| `200` | `200.7` | `1.589` | `2.829` | `2.915` | `2.950` | `64/64` |
| `1,000` | `985.7` | `3.876` | `5.146` | `5.819` | `7.034` | `64/64` |
| **`4,000`** | **`3,766.9`** | **`3.969`** | **`5.189`** | **`5.446`** | **`5.505`** | **`64/64`** |
| `8,000` (saturated) | `6,317.0` | `13.288` | `18.142` | `18.769` | `18.898` | `64/64` |

## Part 4 — CPU-Only Gap Detection & 4-Subprocess Interrupted Recovery (`#16–#17, #20, #30`, `research_round269_part4_cpu_durability.py`)

- **Script:** `research_round269_part4_cpu_durability.py`
- **Results:** `runs_v3/research_round269_part4_cpu_durability/results.json` (`MANIFEST.sha256: OK`, `all_ok=true`, `elapsed_s=0.698`)
- **Gap & financial parity (`#16–#17`):** 3-gen baseline consistent; `[1, 3]` gap caught (`non_contiguous_generation_history`); `led.db` tables present.
- **4-subprocess interrupted recovery (`#20, #30`):**
  - Child 1: `OSError(ENOSPC)` → `reason="storage_exhausted"`, `mutated=True`.
  - Child 2 & Child 3: recovery passes 1 & 2 (`second_pass_mutation_free=True`).
  - Child 4: original `p1` retry → `ok=True`, `final_consistent=True` (`detect_stranded_generation_v269`).

## Part 5 — Live-Writer FP Identity Boundaries & Integrated Scorecard (`#10, #50`, `research_round269_part5_live_fp_scorecard.py`)

- **Script:** `research_round269_part5_live_fp_scorecard.py` (`sha256=acae87823d6eba0934742456b6a4d150f3942c773f7f9663b772205435a41b41`)
- **Results:** `runs_v3/research_round269_part5_live_fp_scorecard/results.json` (`MANIFEST.sha256: OK`, `all_ok=true`, `elapsed_s=0.069`)
- **Live-writer floating-point controls (`#10`):** signed zero (`-0.0` vs `+0.0`) rejected with `mutated=False`; adjacent `nextafter` rejected with `mutated=False`; `store_consistent_after=True`.
- **Integrated scorecard (`#50`):** `deployment_mode=shadow_only`; all present Round 269 parts (`phaseA_fixes`, `part2_openloop_serving`, `part4_cpu_durability`) report `all_ok=true`.

## Part 6 — Structural Row/Doc Identity, Snapshot Drift & Prospective Bounds (`#5–#6, #19, #31, #36, #40`, `research_round269_part6_cpu_contracts.py`)

- **Script:** `research_round269_part6_cpu_contracts.py` (`sha256=0ba85f8c20cea67b9c12e7536d52d18fd7d27090fdc906a1e8d4f50d6cad4486`)
- **Results:** `runs_v3/research_round269_part6_cpu_contracts/results.json` (`MANIFEST.sha256: OK`, `all_ok=true`, `elapsed_s=0.062`)
- **Row & `bids_all` (`args[14]`) probe (`#5–#6`):**
  - `mismatched_xy_rows`: rejected pre-entry (`invalid_matrix_dimension_XY_mismatch`, `mutated=false`).
  - `short_ids_6_of_8`: rejected pre-entry (`immutable_conflict`, `mutated=false`).
  - `reversed_ids`: accepted (`ok=true`, `mutated=true`) — permutation of `bids_all` allowed.
  - `duplicate_ids` (`[b0]*N`): note that `args[14]` in `unified_staged_worker_v158` is `bids_all` (calibration bucket IDs, not unique document IDs), so collapsing all buckets to one value returned `ok=false`, `reason="awaiting_evidence"`, `mutated=true` downstream during calibration rather than a global doc-ID uniqueness error.
- **Snapshot drift (`#19`):** `detect_stranded_generation_v269` caught physical checkpoint version drift (`terminal_version_mismatch_ckpt_vs_meta`).
- **Candidate policy separation (`#31`):** froze distinct specs `fixed_c40_orig_fp32_v1` and `threshold_expanded_c40_orig_fp32_v1`.
- **Manifest cross-check (`#36`):** both Round 267 Part 6 (`MiniLM 1,804q`) and Part 7 (`BGE 1,804q`) `MANIFEST.sha256` verified OK.
- **Exact one-sided 95% Clopper-Pearson upper miss bounds (`#40`):** `n=1,804`: `0.1659%` (`k=0`), `0.2627%` (`k=1`); `n=2,856`: `0.1048%` (`k=0`), `0.1660%` (`k=1`).

## Part 7 — 1M-Document Storage-Temperature Decomposition (`#47–#48`, `research_round269_part7_storage_temp.py`)

- **Script:** `research_round269_part7_storage_temp.py` (`sha256=678978b13ebb6ee85bab07659beb6224f1fa2f2d4617530c91979e2d844e5bac`)
- **Results:** `runs_v3/research_round269_part7_storage_temp/results.json` (`MANIFEST.sha256: OK`, `all_ok=true`, `elapsed_s=1.151`)
- **Dataset:** real cached `real_1m_nq_minilm_fp16.npy` (`1,000,000 × 384` FP16, `128` `C=40` queries, CPU-only, zero GPU VRAM):

| Regime | `p50` (ms) | `p95` (ms) | `p99` (ms) | `minflt` | `majflt` | Parity |
|---|---:|---:|---:|---:|---:|---:|
| `mmap_first_touch` | `0.1745` | `41.2759` | `131.2147` | `3,942` | `264` | `128/128` |
| `mmap_warm` | `0.0334` | `0.0516` | `0.0667` | `25` | `0` | `128/128` |
| `ram_warm` (`load=116.42 ms`) | `0.0343` | `0.0501` | `0.0739` | `14` | `0` | `128/128` |

## Part 3 — E5-Small 1,804-Query Paired Confirmation (`#34–#35`, `research_round269_part3_e5_1804q.py`)

- **Script:** `research_round269_part3_e5_1804q.py` (`sha256=39ced1f8b08daeceef40d785f8e05dc292d64350a39eb9a5780964ce3bb7cce1`)
- **Results:** `runs_v3/research_round269_part3_e5_1804q/results.json` (`MANIFEST.sha256: OK`, `all_ok=false` — honest preservation of `1` order-only miss, `elapsed_s=1539.35`, `encode_s=1264.67`)
- **Paired query manifest:** exact match to Round 267 Part 6/7 (`test1240..test3043`, `query_list_sha256=33b7d36cc2c33b66f70cc487d80bc80fe57f7152db81fc7afb59645830561176`, `1,000,000` distinct real BEIR `nq` passages, declared `query: ` / `passage: ` prefixes).

### Three-Encoder Paired 1,804-Query Summary

| Encoder | `fp16_raw` Exact | `fp16_raw` Set Omissions | `C=40` FP32 Exact | `C=40` Set Omissions | `C=40` Order-Only Failed QIDs | `C=40` `U_95` |
|---|---:|---:|---:|---:|---|---:|
| `all-MiniLM-L6-v2` (R267 P6) | — | — | `1,804/1,804` | `0` | `[]` | `0.1659%` |
| `BAAI/bge-small-en-v1.5` (R267 P7) | `1,356/1,804` | `90` | `1,803/1,804` | `0` | `["test2896"]` | `0.2627%` |
| `intfloat/e5-small-v2` (R269 P3) | `1,053/1,804` | `183` | `1,803/1,804` | `0` | `["test1879"]` | `0.2627%` |

- **Three-encoder composite union:** `["test1879", "test2896"]` (`2/1,804` order-only misses; **`0` document-set omissions across all `5,412` encoder-query evaluations**).

## Open Gates
- Exact numerical replay & FP64 adjudication of discordant pairs `test2896` (BGE) and `test1879` (E5) (`#33, #38–#39`).
- Pre-entry check if degenerate single-bucket `bids_all` should be rejected before calibration mutation.
- Independent native Windows verification of `round269_worker.py` (`8df2035`) and Parts 3–7.
- Autonomous permanent writes and shared production serving remain in **shadow mode**.
