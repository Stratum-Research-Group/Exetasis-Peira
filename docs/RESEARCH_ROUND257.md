# Research Round 257

- **Review baseline:** `6ae02aa` (independent Windows review of `8abbed9`)
- **Frozen prior workers (all untouched):**
  - `round241_worker.py` (`sha256=11382e6224622a511c2ad833f9a53d2ab990756673922fde030115f1f96f68cc`)
  - `round255_worker.py` (`sha256=0ab955c34027be78a75dd5b862b5d0b66c1f3f6e2561a76206bc503654f8446f`)
- **New versioned worker:** `round257_worker.py` (`sha256=60615ae2c1d6ebf441a1a1fdaf8af9cb051619e28723fdb959772e28cde4095c`)

## Phase A — Thread-Isolated Connection Hook & Truthful Partial-Mutation Reporting (`#1–#6`, `research_round257_phaseA_isolation_and_truth.py`)

- **Script:** `research_round257_phaseA_isolation_and_truth.py`
- **Results:** `runs_v3/research_round257_phaseA_isolation_and_truth/results.json` (`MANIFEST.sha256: OK`, `all_ok=true`, `elapsed_s=0.289`)
- **Fixes for both P0 findings from review `6ae02aa`:**
  1. **Refcounted, TLS-scoped connection isolation (`#1–#2`):** replaces unguarded global `sqlite3.connect` reassignment with `_HOOK_LOCK`-refcounted `_scoped_zero_busy_connect()` dispatching via `_TLS.zero_busy_depth`. Unrelated threads always receive their exact requested `busy_timeout=3000` (even during overlap), and `sqlite3.connect` is restored identically once the final worker exits under any completion order or exception.
  2. **Truthful partial-mutation reporting (`#3–#5`):** snapshots durable state (`led_rows`, `stg_props`, `stg_pending`, `stg_ckpt_ver`, `pub_count`, `ckpt_sha256`) before delegation and re-reads after any failure/lock timeout. If any artifact changed, returns `mutated=True`, `requires_recovery=True`, `mutated_fields=[...]`, `outcome="partial_mutation_pending_recovery"`.
  3. **Explicit deadline separation (`#6`):** reports `lock_budget_ms` and `total_elapsed_ms` separately.
- **Verified Results (Linux):**
  - `isolation_a_then_b`, `isolation_b_then_a`, `isolation_exception_in_a`: all `ok=True`, `after_connect_identical=True`, `inside_a/b=0`, **`during_overlap/between/after=3000`**.
  - `concurrent_real_writers`: `ok=True`, `after_connect_identical=True`, `unrelated_mid_bt=3000`, `unrelated_after_bt=3000`.
  - `partial_mutation_truthfulness`: **`worker_ok=False, worker_mutated=True, worker_requires_recovery=True, outcome="partial_mutation_pending_recovery"`**, `mutated_fields=["ckpt_sha256", "led_rows", "stg_ckpt_ver", "stg_pending", "stg_props"]`, `rec1_ok=True`, `rec2_idempotent_noop=True`, `reservation_count_after_recovery=2`.
  - `preadmission_timeout_50ms`: `ok=True`, `mutated=False`, `requires_recovery=False`, `outcome="timeout_before_mutation"`, `lock_budget_ms=50.0`, **`total_elapsed_ms=50.114`**.

## Part 2 — Pre-Emission Authorization Fence & Deterministic 64k Lifecycle (`#9–#11`, `research_round257_part2_emission_fence_64k.py`)

- **Script:** `research_round257_part2_emission_fence_64k.py`
- **Results:** `runs_v3/research_round257_part2_emission_fence_64k/results.json` (`MANIFEST.sha256: OK`, `all_ok=true`, `elapsed_s=1.072`)
- **Setup:** `64,000` requests (`32,000` per store across overlapping IDs `0..255`), independent pre-assigned epoch schedule guaranteeing `empty=2,000`, `sparse=2,000`, and `full=28,000` on **both** stores `A` and `B`, with deterministic race injection on every `200`th request and persistent race injection on every `1,000`th request.
- **Results:**
  - Without fence: **`315` unauthorized disclosures**.
  - With final pre-emission fence (`MAX_RETRIES=2`): **`432` races detected**, **`374` retries**, **`63,942` emitted**, **`58` fail-closed refusals**, **`0` unauthorized disclosures**.

## Part 3 — Real 48-Case Staged-Writer Matrix & Competing Recovery on `v257` (`#7–#8`, `research_round257_part3_v257_matrix_and_recovery.py`)

- **Script:** `research_round257_part3_v257_matrix_and_recovery.py`
- **Results:** `runs_v3/research_round257_part3_v257_matrix_and_recovery/results.json` (`MANIFEST.sha256: OK`, `all_ok=true`, `elapsed_s=10.795`)
- **48-case staged-writer matrix (`sqlite=3.55.0`):** `committed=12`, `timeouts=36`, `mutated_on_timeout=0`, **`within_5ms=35/36`**, **`within_15ms=36/36`**, `overshoot p50=0.151 ms / p95=0.795 ms / p99=3.999 ms / max=5.359 ms`, `after_connect_identical=True`.
- **Interrupted recovery + competing pub (`round257_worker.py`):** `ok=True`, `competing_blocked=True`, `generations=[1, 2, 3]`, `reservations=["p0", "p1", "p2"]`, `idempotent_noop=True`, `serial_validation_ok=True`.

## Part 4 — `e5-small-v2` `p64` vs `p72` Under Dynamic Eligibility (`#14`, `research_round257_part4_e5_dynamic_elig.py`)

- **Script:** `research_round257_part4_e5_dynamic_elig.py`
- **Results:** `runs_v3/research_round257_part4_e5_dynamic_elig/results.json` (`MANIFEST.sha256: OK`, `all_ok=true`, `elapsed_s=53.126`)
- **Results (`nfcorpus`, `K=128`, `5` seeds `2571..2575`):**
  - `full`: `p64=98.29% (min=96.61%, 4/5)` vs **`p72=98.88% (min=97.21%, 5/5)`**.
  - `churn_30pct`: `p64=97.61% (min=95.96%, 4/5)` vs **`p72=98.50% (min=96.84%, 4/5)`** (honest near-floor dip under 30% churn).
  - `hard_margin_top5_revoked`: `p64=98.37% (min=97.64%, 5/5)` vs **`p72=98.99% (min=98.21%, 5/5)`**.

## Part 5 — Multi-Corpus `K=128` vs `K=256` at Matched Decoded Bytes (`#15`, `research_round257_part5_multicorpus_k128_k256.py`)

- **Script:** `research_round257_part5_multicorpus_k128_k256.py`
- **Results:** `runs_v3/research_round257_part5_multicorpus_k128_k256/results.json` (`MANIFEST.sha256: OK`, `all_ok=true`, `elapsed_s=132.028`)
- **Results (`minilm_l6`, `C=50`, `2` seeds, matched to `K=128, p=32`):**
  - `scifact` (`5,183` docs): **`K=128`** (`build=0.186s`, `1.223 MB`, `0.547 MB`, **`96.79%`**, `0.906/2.434 ms`, `1021.1 QPS`) vs `K=256` (`build=0.455s`, `1.419 MB`, `0.550 MB`, `94.84%`, `0.422/3.171 ms`, `1820.6 QPS`).
  - `fiqa` (`57,638` docs): **`K=128`** (`build=2.273s`, `11.609 MB`, `3.314 MB`, **`100.19%`**, **`4.197/22.083 ms`**, **`202.1 QPS`**) vs `K=256` (`build=2.274s`, `11.806 MB`, `3.309 MB`, `99.56%`, `5.767/49.200 ms`, `126.1 QPS`).
- **Conclusion:** Combined with `scidocs` (Round 255 Part 6), **`K=128` outperforms `K=256` on both retention and `p99` tail latency across `3/3` corpora**, with `2.23×` lower `p99` and `1.60×` higher `QPS` on `fiqa`.

## Part 6 — High-Power `arguana` 3-Arm Frozen `β=2.0` Transfer (`#13`, `research_round257_part6_arguana_b2_transfer.py`)

- **Script:** `research_round257_part6_arguana_b2_transfer.py`
- **Results:** `runs_v3/research_round257_part6_arguana_b2_transfer/results.json` (`MANIFEST.sha256: OK`, `all_ok=true`, `elapsed_s=57.724`)
- **Results (`arguana`, `8,674` docs, `703` held-out eval queries, `K=128`, `C=50`):**
  - `minilm_l6`: `mix=99.97% ([0.204, 0.333] ms)` | `const=99.87% ([0.180, 0.599] ms)` | `ent=99.93% ([0.178, 0.585] ms)` | `Δ(e-c)=+0.00019 (1W/0L/702T)`, `Δp99=-0.014 ms`.
  - `bge_small`: `mix=99.33% ([0.417, 0.656] ms)` | `const=99.69% ([0.290, 1.695] ms)` | `ent=99.66% ([0.233, 1.798] ms)` | `Δ(e-c)=-0.00014 (1W/1L/701T)`, `Δp99=+0.104 ms`.
- **Takeaway across `scifact` + `nfcorpus` + `arguana` (`2,030` fresh eval queries):** Frozen `β=2.0` is budget-feasible with `5W/2L` vs `const_margin` (`CI95` spans `0`), while randomized fixed-probe `mixture` consistently achieves the lowest `p99` tail latency.

## Part 7 — Genuine 1,000,000-Document Original-FP32 Reranking (`#12`, `research_round257_part7_real_1m_orig_fp32.py`)

- **Script:** `research_round257_part7_real_1m_orig_fp32.py`
- **Results:** `runs_v3/research_round257_part7_real_1m_orig_fp32/results.json` (`MANIFEST.sha256: OK`, `all_ok=true`, `encode_s=833.11`, `elapsed_s=871.16`, `peak_vram_mb=5005.01`)
- **Setup:** First **`1,000,000` distinct real BEIR `nq` passages** re-encoded in **original FP32** (`all-MiniLM-L6-v2`, `384`-d) in memory (`cache_align_max_err_first1000=3.66e-4`), evaluated across `128` real `nq` queries on CUDA (`max_quant_abs_err=1.21e-4`, `mean_quant_abs_err=7.13e-6`, `max_score_diff_fp16=3.06e-4`, `max_score_diff_wide_c20=4.89e-5`).
- **Results vs exact original FP32:**
  - `fp16_raw`: `113/128` (`88.28%` exact ordered, `99.8438%` recall@10).
  - `c20_fp16_widened_rerank`: `125/128` (`97.66%` exact ordered, `100.0%` recall@10).
  - **`c20_orig_fp32_rerank`: `128/128` (`100.00%` exact ordered, `100.00%` recall@10)**.
  - `c50_fp16_widened_rerank`: `125/128` (`97.66%`); **`c50_orig_fp32_rerank`: `128/128` (`100.00%`)**.
- **Conclusion:** At full **1M real-document scale**, `C=20` FP16 candidate generation incurs **`0` candidate-selection loss** (`128/128` exact ordered with original FP32 rerank); all `3/128` (`2.34%`) residual order swaps in widened-FP16 rerank are strictly storage-quantization effects.

## Open Gates
- Independent native Windows verification of `round257_worker.py` (`#1–#8`) and Part 2 (`#9–#11`).
- Autonomous permanent writes and shared production serving remain in **shadow mode**.
