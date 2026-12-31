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

## Open Gates
- Independent native Windows verification of `round269_worker.py` and Round 269 Phase A/Part 2.
- Remaining Batch D prospective items: `E5-small` `1,804`-query confirmation (`#34`) and exact `test2896` replay (`#33`).
- Autonomous permanent writes and shared production serving remain in **shadow mode**.
