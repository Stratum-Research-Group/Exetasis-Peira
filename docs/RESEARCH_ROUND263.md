# Research Round 263

- **Review baseline:** `2f25116` (independent native Windows review of `6b274fd` / `round261_worker.py`).
- **Prior workers (all untouched):** `round241_worker.py` through `round261_worker.py` (`92b395ef6fa6118346f94fb4dda5b630925d3fd2e27bdda6bab4c1c5f77bb486`).
- **New versioned worker:** `round263_worker.py` (`sha256=fc722ef6fd2f2853ee7cbe9c6f202ec62df3ac87c73b1d3a25dd821821e8fddc`).

## Phase A — All 3 P0 Findings from Windows Review `2f25116` Fixed (`#1–#5, #9, #11–#12, #16–#17`)

- **Script:** `research_round263_phaseA_fixes.py`
- **Results:** `runs_v3/research_round263_phaseA_fixes/results.json` (`MANIFEST.sha256: OK`, `all_ok=true`, `elapsed_s=0.099`)
- **Verified root-cause fixes:**
  1. **Zero-tolerance immutable operation identity (`#1–#4, #9`):**
     - Reproduced the `+5e-13` pre-entry bypass on frozen `round261_worker.py` (`atol=1e-12` let it enter the inner worker).
     - `round263_worker.py` uses exact `np.array_equal` IEEE-754 equality (zero tolerance) and rejects **`4/4` perturbations (`1_ulp`, `5e-13`, `1e-12`, `2e-12`) pre-entry** (`reason="immutable_conflict"`, `mutated=False`, `pending_intact=True`, `outcome="conflict_rejected_before_inner_worker"`), and exact original retry commits cleanly (`v263_exact_original_retry_ok=True`).
     - Rejects **`5/5` malformed inputs** pre-entry (`nan_delta`, `inf_xq`, `shape_2d`, `bool_fact_id`, `float_target_rev`).
     - Distinguishes missing proposals (`None`) from locked, malformed, and unreadable proposal records.
  2. **Cursor-level `executescript` clamping (`#11–#12`):**
     - `_LexerZeroBusyCursorV263.executescript` routes through `_clamp_pragma_script_lexer`.
     - Verified: `cursor_executescript_bt=0`, `conn_executescript_bt=0`, `multiline_literal_preserved=True`, `unrelated_bt_preserved=3000`.
  3. **Strict availability validator (`#16–#17`):**
     - `validate_availability_v263` passes **`9/9` controls**, rejecting `101/-1/100`, booleans, negative disclosures/mismatches, `NaN` threshold with zero service, `inf`, `101.0`, `0/0`, and accepting valid `99/100`.

## Part 2 — Sustained 1,000-Batch Wall-Clock GPU Batching, Heterogeneous Masks & Sparse Controls (`#31, #34–#37`, `research_round263_part2_sustained_gpu_batching.py`)

- **Script:** `research_round263_part2_sustained_gpu_batching.py`
- **Results:** `runs_v3/research_round263_part2_sustained_gpu_batching/results.json` (`MANIFEST.sha256: OK`, `all_ok=true`, `elapsed_s=16.68`, `peak_vram_mb=240.04`)
- **Sustained `1,000`-batch wall-clock throughput (`100k × 384` FP32 `real_100k_fiqa_tcov_minilm.npz`, independent CPU FP32 oracle validated):**

| Batch | Timed batches | Total reqs | Wall (s) | Sustained QPS | Batch `p50` (ms) | Batch `p99` (ms) | CPU oracle |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `1` | `1,000` | `1,000` | `2.620` | `381.7` | `2.696` | `3.020` | `1/1` |
| `8` | `1,000` | `8,000` | `2.660` | `3,008.0` | `2.743` | `3.099` | `8/8` |
| `16` | `1,000` | `16,000` | `2.867` | `5,581.2` | `2.973` | `3.313` | `16/16` |
| `32` | `1,000` | `32,000` | `2.964` | `10,796.4` | `3.053` | `3.532` | `32/32` |
| **`64`** | **`1,000`** | **`64,000`** | **`3.068`** | **`20,859.8`** | **`3.263`** | **`3.691`** | **`64/64`** |

- **Heterogeneous per-query masks (`#36`, `B=32`, `200` batches):** **`10,946.0 QPS`** sustained wall-clock (zero overhead vs `10,796.4 QPS` shared mask).
- **Sparse `<10` / `0`-eligible GPU controls (`#37`):** **`7/7 OK`** (`0→0, 1→1, 4→4, 9→9, 10→10, 19→10, 20→10`), **`0` ineligible IDs returned**.

## Part 3 — 3-Way Concurrent Races, All-API Lock Waits & Path-Alias Lock Reclaim (`#6, #10, #13, #15`, `research_round263_part3_batchAB_races.py`)

- **Script:** `research_round263_part3_batchAB_races.py`
- **Results:** `runs_v3/research_round263_part3_batchAB_races/results.json` (`MANIFEST.sha256: OK`, `all_ok=true`, `elapsed_s=0.167`)
- **3-way concurrent races (`#10`, `2`, `8`, `16` threads):** `9/9` near-identical `+5e-13` perturbations rejected pre-entry (`immutable_conflict`), `stranded_check_consistent=True` at every thread count (`#6`).
- **Actual lock-wait duration under real competing writer (`#13`):**
  - `conn_execute`: **`0.104 ms`** (immediate `OperationalError`)
  - `conn_executescript` (`PRAGMA busy_timeout=500`): **`0.118 ms`** (clamped)
  - `cur_execute`: **`0.094 ms`** (immediate `OperationalError`)
  - `cur_executescript` (`PRAGMA busy_timeout=500`): **`0.100 ms`** (clamped)
- **Path-alias lock reclamation (`#15`, raw / symlink / resolved):** `3/3` acquired, **`retained_locks_after_release = 0`**.

## Part 4 — BEIR Quora Batched GPU Replication, Revocation Retry & Microbatch Controller (`#38, #43, #47`, `research_round263_part4_quora_revocation_microbatch.py`)

- **Script:** `research_round263_part4_quora_revocation_microbatch.py`
- **Results:** `runs_v3/research_round263_part4_quora_revocation_microbatch/results.json` (`MANIFEST.sha256: OK`, `all_ok=true`, `elapsed_s=8.99`)
- **BEIR `quora` `20k` batched GPU (`#43`, `200` timed batches, `mean_cos=0.049`, independent CPU FP32 oracle):**
  - `B=1`: `443.7 QPS` (`1/1`) | `B=8`: `3,519.6 QPS` (`8/8`) | `B=16`: `6,890.0 QPS` (`16/16`) | `B=32`: `13,556.9 QPS` (`32/32`) | **`B=64`: `26,735.9 QPS` (`64/64`, `60.3×` vs `B=1`)**.
- **Mid-flight revocation retry (`#38`, `B=32`, `3` winners revoked):**
  - Selective retry (`Qg[affected]`): `73.279 ms` (`0` disclosures, cold fancy-index launch) vs warm contiguous full-batch retry: **`3.008 ms`** (`0` disclosures, `29` unaffected queries recomputed).
- **Causal microbatch controller (`#47`):** `low` (`mean B=1.0`) → `bursty` (`21.2`) → `saturated` (`64.0`).

## Part 5 — Disjoint 320-Query 1M NQ Confirmation, Error Decomposition & Batched 1M FP16+C20 FP32 Rerank (`#39, #41–#42`, `research_round263_part5_1m_disjoint_batched.py`)

- **Script:** `research_round263_part5_1m_disjoint_batched.py`
- **Results:** `runs_v3/research_round263_part5_1m_disjoint_batched/results.json` (`MANIFEST.sha256: OK`, `all_ok=true`, `encode_s=1180.34`, `elapsed_s=1249.01`)
- **Corpus:** exact first `1,000,000` distinct real BEIR `nq` passages (`all-MiniLM-L6-v2`, 384-d) × **genuinely disjoint `queries[320:640]`** (zero overlap with Round 257 `[0:128]` and Round 261 `[0:320]`):

| Arm | Exact ordered | Misses | Set omissions | Order-only | Recall@10 % | 95% upper miss bound |
|---|---:|---:|---:|---:|---:|---:|
| `fp16_raw` | `273/320` (`85.31%`) | `47` | `5` | `42` | `99.8438%` | `18.3424%` |
| `c20_fp16_widened_rerank` | `318/320` (`99.38%`) | `2` | `0` | `2` | `100.0000%` | `1.9543%` |
| **`c20_orig_fp32_rerank`** | **`320/320` (`100.00%`)** | **`0`** | **`0`** | **`0`** | **`100.0000%`** | **`0.9318%`** |

- Combined across both disjoint `320`-query halves (`[0:320]` + `[320:640]` = **`640` distinct real queries**): **`640/640` (`100.00%`, `0` misses, one-sided 95% upper bound `0.467%` `< 0.5%`)**.
- **Batched `1M` FP16 candidate retrieval + `C=20` original-FP32 reranking (`#39`, `peak_vram_mb=1061.29`):**
  - `B=1`: `247.6 QPS` | `B=8`: `1,278.2 QPS` | `B=16`: `2,408.3 QPS` | `B=32`: `4,429.0 QPS` | **`B=64`: `7,769.6 QPS` (`31.4×` vs `B=1`)**.

## Part 6 — BEIR `webis-touche2020` & `climate-fever` Batched GPU Replication + Shadow Scorecard (`#43, #49–#50`, `research_round263_part6_touche_cf_shadow.py`)

- **Script:** `research_round263_part6_touche_cf_shadow.py`
- **Results:** `runs_v3/research_round263_part6_touche_cf_shadow/results.json` (`MANIFEST.sha256: OK`, **honest `all_ok=false` preserved**, `elapsed_s=25.30`)
- **`climate-fever` (`10k`, `128` queries, `100` timed batches):**
  - `B=1`: `460.9 QPS` (`1/1`) | `B=8`: `3,655.8 QPS` (`8/8`) | `B=32`: `14,340.0 QPS` (`32/32`) | **`B=64`: `28,309.7 QPS` (`64/64`, `100%` CPU oracle)**.
- **`webis-touche2020` (`10k`, `49` queries, `100` timed batches — tie/order divergence preserved!):**
  - `B=1`: `457.8 QPS` (`1/1`) | `B=8`: `3,656.7 QPS` (**`6/8`**, `cpu_oracle_ok=False`) | `B=32`: `14,262.9 QPS` (**`29/32`**, `cpu_oracle_ok=False`).
  - Honest negative finding: batched cuBLAS `torch.topk` diverged on `3/32` `webis-touche2020` queries vs CPU `np.argsort(..., kind="stable")` (tie/FP-reduction ordering in `webis-touche2020`).
- **Shadow scorecard (`#49–#50`):** `5/5` prior Round 263 parts verified `all_ok=true`; `deployment_mode = "shadow_only"`.

## Part 7 — Root-Cause Proof for `webis-touche2020` Divergence (`#42–#43`, `research_round263_part7_touche_rootcause.py`)

- **Script:** `research_round263_part7_touche_rootcause.py`
- **Results:** `runs_v3/research_round263_part7_touche_rootcause/results.json` (`MANIFEST.sha256: OK`, `all_ok=true`, `elapsed_s=15.46`)
- **All `3/3` mismatches (`query_idx = 3, 4, 13`) proven to be exact score ties (`set_equal=True`, `has_exact_cpu_score_tie=True`, `max_abs_fp32_score_diff ≤ 4.17e-7`):**
  - `query 3`: docs `1953`, `1955` tied at `0.630907`
  - `query 4`: docs `3293`, `3294` tied at `0.573286`
  - `query 13`: docs `4220`, `4221`, `4222` 3-way tied at `0.615467`
- **`C=20` tie-safe CPU FP32 `lexsort` reranking restores `32/32` (`100.00%`) exact ordered parity** (`raw_gpu_topk_matches="29/32"` → `c20_tiesafe_rerank_matches="32/32"`).

## Open Gates
- Independent native Windows verification of `round263_worker.py` (`ccd25cb`).
- Autonomous permanent writes and shared production serving remain in **shadow mode**.
