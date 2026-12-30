# Research Round 255

- **Review baseline:** `00f3849` (independent Windows review of Round 253 and Round 254 Phase A `3c9858c`)
- **Frozen prior workers (untouched):**
  - `round241_worker.py` (`sha256=11382e6224622a511c2ad833f9a53d2ab990756673922fde030115f1f96f68cc`)
  - `round254_worker.py` (`sha256=074d0f3c85e33405bd1b3748ee13d52411a5dc5cfcc59753b31990a03b533db9`)
  - `round254b_worker.py` (`sha256=b9592f4dcaf07df889031df7eb26b9bb20f3ccf468532ea20e38368df4397b0f`)
- **New versioned worker:** `round255_worker.py` (`sha256=0ab955c34027be78a75dd5b862b5d0b66c1f3f6e2561a76206bc503654f8446f`)

## Phase A — Integrated `perf_counter()` Bounded Deadline Worker (`#1–#6`, `research_round255_phaseA_integrated_deadline.py`)

- **Script:** `research_round255_phaseA_integrated_deadline.py`
- **Results:** `runs_v3/research_round255_phaseA_integrated_deadline/results.json` (`MANIFEST.sha256: OK`, `all_ok=true`, `elapsed_s=9.091`)
- **Fixes for all 4 Windows findings from `00f3849`:**
  1. Consistent **`time.perf_counter()`** clock domain across deadline creation, retries, admission probes, and elapsed reporting (eliminating Windows `time.monotonic()` `15.625 ms` tick overshoot).
  2. **Pre-`COMMIT` deadline recheck** immediately after callback `fn(conn)` returns; rolls back expired transactions (`reason="deadline_expired_before_commit"`).
  3. **Exactly-once callback execution**: rolls back partial SQL writes and resets `in_tx=False` before retrying on lock errors inside `fn(conn)`; retries only `COMMIT` (without re-running `fn(conn)`) on lock errors at `COMMIT`.
  4. **`BEGIN EXCLUSIVE` admission probe** (detecting competing `DELETE`-mode readers before entering the worker) + **`_ZeroBusyConn`** subclass clamping any inner `PRAGMA busy_timeout=...` back to `0` + structured normalization of all SQLite busy/locked `OperationalError` exceptions.
  5. Retains the fail-closed competing-writer recovery gate (`pending_recovery_required`) from `round254b_worker.py`.
- **Linux Results (`sqlite=3.55.0`, `clock_domain="time.perf_counter"`):**
  - 48-trial deadline matrix: **`12` `timely_commit`, `36` `timely_timeout`, `0` `late_commit`, `0` `late_timeout`**, **`max_overshoot_ms=0.250`**.
  - Slow callback (`90 ms` vs `50 ms` budget): `ok=True`, `reason="deadline_expired_before_commit"`, `n_rows=0`.
  - Controlled mid-callback lock error after `INSERT`: `ok=True`, `fn_attempts=2`, **`n_rows=1`** (zero duplicates).
  - Live `unified_staged_worker_v255` under competing `DELETE`-mode reader (`50 ms` budget):
    - `pub_reader`: `ok=True`, `sqlite_lock_timeout`, `committed=False`, **`50.123 ms`**, `pub_versions_after=[1]`.
    - `led_reader`: `ok=True`, `sqlite_lock_timeout`, `committed=False`, **`50.108 ms`**, `pub_versions_after=[1]`.
    - `stg_reader`: `ok=True`, `sqlite_lock_timeout`, `committed=False`, **`50.114 ms`**, `pub_versions_after=[1]`, `unhandled=null`.

## Part 2 — Authoritative Schedule Completeness (`#9`, `research_round255_part2_authoritative_schedule.py`)

- **Script:** `research_round255_part2_authoritative_schedule.py`
- **Results:** `runs_v3/research_round255_part2_authoritative_schedule/results.json` (`MANIFEST.sha256: OK`, `all_ok=true`, `elapsed_s=0.002`)
- **Validator (`_validate_queue_batch_v255`):** enforces nonempty unique non-negative `int` `expected_qids`, nonempty `expected_schedule` with exact key equality (`set(expected_schedule) == set(expected_qids)`), valid non-negative `int` epochs present in `auth_history`, exact 1-to-1 bijection with returned responses, zero duplicate/out-of-range/revoked doc IDs, and exact `min(10, eligible)` cardinality.
- **Results:** `1/1` positive control accepted; **`12/12` negative controls rejected** (`empty_expected_qids`, `empty_expected_schedule`, `dup_expected_qid`, `extra_schedule_key`, `missing_schedule_key`, `bool_schedule_epoch`, `unknown_schedule_epoch`, `dup_returned_qid`, `missing_returned_qid`, `substituted_qid`, `wrong_auth_rev`, `revoked_doc_returned`).

## Part 3 — Original FP32 Precision Equivalence (`#11`, `research_round255_part3_fp32_orig_equiv.py`)

- **Script:** `research_round255_part3_fp32_orig_equiv.py`
- **Results:** `runs_v3/research_round255_part3_fp32_orig_equiv/results.json` (`MANIFEST.sha256: OK`, `all_ok=true`, `elapsed_s=24.757`)
- **Setup:** `100,000 × 384` original FP32 real embeddings (`real_100k_fiqa_tcov_minilm.npz`) and `1,000` real queries on CUDA, separating quantization loss from candidate-selection loss against exact original FP32.
- **Results vs original FP32 (`max_quant_abs_err=1.22e-4`, `mean_quant_abs_err=7.13e-6`, `max_score_diff_fp16=3.09e-4`, `max_score_diff_wide_c20=5.88e-5`):**
  - `fp16_raw`: `851/1,000` (`85.10%` exact ordered, `99.75%` recall@10).
  - `c20_fp16_widened_rerank`: `986/1,000` (`98.60%` exact ordered, `99.98%` recall@10).
  - **`c20_orig_fp32_rerank`: `1,000/1,000` (`100.00%` exact ordered, `100.00%` recall@10)**.
  - `c50_fp16_widened_rerank`: `986/1,000` (`98.60%`); `c50_orig_fp32_rerank`: `1,000/1,000` (`100.00%`).
- **Conclusion:** `C=20` FP16 candidate generation incurs **`0` candidate-selection loss**; all `14/1,000` residual exact-order differences come from reranking with widened FP16 vectors rather than original FP32 vectors.

## Part 4 — Frozen `e5-small-v2` `p=72` Fresh-Seed Retention Floor (`#12`, `research_round255_part4_e5_p72_fresh_seeds.py`)

- **Script:** `research_round255_part4_e5_p72_fresh_seeds.py`
- **Results:** `runs_v3/research_round255_part4_e5_p72_fresh_seeds/results.json` (`MANIFEST.sha256: OK`, `all_ok=true`, `elapsed_s=34.69`)
- **Setup:** BEIR `nfcorpus` (`3,633` docs, `e5-small-v2`, `K=128`, `C=50`), `10` fresh unseen clustering seeds (`1101..1110`), preregistered `97.0%` worst-case retention floor.
- **Results:**
  - `p64`: `mean=98.23%`, `min=97.34%`, `max=99.42%`, `std=0.70%`, `10/10 >= 97.0%`.
  - **`p72` (frozen):** **`mean=98.90%`**, **`min=97.62%`**, `max=100.25%`, `std=0.84%`, **`10/10 >= 97.0%`**.

## Part 5 — 3-Arm Equal-Budget Comparison & Frozen `β=2.0` Transfer (`#13–#14`, `research_round255_part5_threearm_feff_transfer.py`)

- **Script:** `research_round255_part5_threearm_feff_transfer.py`
- **Results:** `runs_v3/research_round255_part5_threearm_feff_transfer/results.json` (`MANIFEST.sha256: OK`, `all_ok=true`, `elapsed_s=81.798`)
- **Setup:** Fresh untouched corpora (`scifact` `150` eval, `nfcorpus` `162` eval, `K=128`, `C=50`, `minilm_l6` & `bge_small`), identical indexes, interleaved execution across `mixture`, `const_margin` (`k0=1.75`), and frozen **`β=2.0` `entropy_b2`**.
- **Results:**
  - `scifact | minilm_l6`: `mix=96.14%/0.509MB`, `const=98.41%/0.511MB`, **`ent=98.76%/0.511MB`** (`drift=0.00%` vs `const`) | `Δ(e-c)=+0.002183 [0.0, +0.006549]` (`2W/0L/148T`), `Δ(e-m)=+0.016066 [-0.000218, +0.037824]`.
  - `scifact | bge_small`: `mix=98.15%/0.702MB`, `const=100.0%/0.695MB`, **`ent=100.0%/0.695MB`** (`drift=+0.10%` vs `const`) | `Δ(e-c)=0.000000` (`0W/0L/150T`), `Δ(e-m)=+0.013333 [0.0, +0.033333]`.
  - `nfcorpus | minilm_l6`: `mix=96.33%/0.537MB`, `const=97.34%/0.556MB`, **`ent=97.83%/0.561MB`** (`drift=+0.89%` vs `const`) | `Δ(e-c)=+0.001471 [-0.001445, +0.005244]` (`2W/1L/159T`), `Δ(e-m)=+0.004547 [-0.005550, +0.015979]`.
  - `nfcorpus | bge_small`: `mix=99.45%/0.695MB`, `const=99.90%/0.719MB`, **`ent=99.90%/0.719MB`** (`drift=+0.02%` vs `const`) | `Δ(e-c)=0.000000` (`0W/0L/162T`), `Δ(e-m)=+0.001455 [-0.000761, +0.003941]`.
- **Conclusion:** Frozen `β=2.0` matches or exceeds both `const_margin` (`4/4` non-negative, `4W/1L/619T`) and `mixture` (`4/4` positive point estimates, `27W/14L`), while `CI95` still touches/spans `0` and `mixture` retains lower `p99` (`0.64–1.388 ms` vs `1.486–1.814 ms`).

## Part 6 — Optimal Centroid Count `K` at Equal Decoded Bytes (`#15`, `research_round255_part6_optimal_k_equal_bytes.py`)

- **Script:** `research_round255_part6_optimal_k_equal_bytes.py`
- **Results:** `runs_v3/research_round255_part6_optimal_k_equal_bytes/results.json` (`MANIFEST.sha256: OK`, `all_ok=true`, `elapsed_s=206.31`)
- **Setup:** BEIR `scidocs` (`25,657` docs, `500` cal / `500` eval, `C=50`, `3` clustering seeds), `K ∈ {64, 128, 256}` matched on calibration split to `K=128, p=32`.
- **Results:**
  - `minilm_l6`: `K=64` (`1.571 MB`, `99.06±0.24%`, `1.467/1.997 ms`, `669.3 QPS`) | **`K=128` (`1.587 MB`, `99.55±0.05%`, `1.452/1.930 ms`, `674.7 QPS`)** | `K=256` (`1.578 MB`, `99.50±0.14%`, `1.501/2.143 ms`, `643.4 QPS`).
  - `bge_small`: `K=64` (`1.609 MB`, `99.94±0.10%`, `1.561/2.204 ms`, `620.3 QPS`) | **`K=128` (`1.593 MB`, `99.98±0.04%`, `1.509/2.010 ms`, `647.5 QPS`)** | `K=256` (`1.587 MB`, `100.11±0.07%`, `1.655/2.311 ms`, `585.1 QPS`).
- **Conclusion:** At equal decoded bytes (`±1.01%`), **`K=128` is the Pareto-dominant operating point** on both encoders (lowest `p50`, lowest `p99`, highest `QPS`, and lowest seed variance `±0.04–0.05%`).

## Open Gates
- Independent native Windows verification of `round255_worker.py` (`#1–#6`), Part 2 (`#9`), and Round 254 Parts 2–4 (`bc8be3a..8c0586a`).
- Autonomous permanent writes and shared production serving remain in **shadow mode**.
