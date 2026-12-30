# Research Round 258

- **Prior HEAD:** `102f9a8178ef3559e96a7d73ba741584d9dda2af` (all Round 254–257 items complete, awaiting independent native Windows review)
- **Frozen workers (all untouched):** `round241_worker.py` (`11382e622462...`), `round257_worker.py` (`60615ae2c1d6...`)

## Part 1 — `trec-covid` (`171,332` Docs) `K=128/256/512` Equal-Byte Scaling (`research_round258_part1_trec_covid_scaling.py`)

- **Script:** `research_round258_part1_trec_covid_scaling.py`
- **Results:** `runs_v3/research_round258_part1_trec_covid_scaling/results.json` (`MANIFEST.sha256: OK`, `all_ok=true`, `encode_s=133.3`, `elapsed_s=141.8`)
- **Setup:** Unseen BEIR `trec-covid` (`171,332` docs, `50` queries, `all-MiniLM-L6-v2`, `C=50`, `2` seeds, GPU spherical k-means), matched to `K=128, p=32` decoded bytes (`±0.08%`).
- **Results (`exact_ndcg10` reference):**
  - **`K=128` (`p=32, 32`):** **`build=0.311s`**, **`idx=34.12 MB`**, `mb=11.419 (+0.00%)`, **`ret=99.85%`**, **`p50=13.192 ms`**, `p99=16.026 ms`, **`74.8 QPS`**.
  - `K=256` (`p=68, 60`): `build=0.375s`, `idx=34.317 MB`, `mb=11.422 (+0.02%)`, `ret=99.81%`, `p50=14.012 ms`, **`p99=15.699 ms`**, `71.0 QPS`.
  - `K=512` (`p=128, 120`): `build=0.392s`, `idx=34.710 MB`, `mb=11.410 (-0.08%)`, `ret=99.81%`, `p50=14.340 ms`, `p99=17.214 ms`, `70.2 QPS`.
- **Scaling Conclusion (`33×` range: `N = 5,183` → `171,332`):** Across `scifact`, `scidocs`, `fiqa`, and `trec-covid`, **`K=128`** at matched decoded bytes consistently delivers the best retention, fastest build time, smallest index footprint, fastest `p50`, and highest `QPS`.

## Part 2 — 768-d `bge-base-en-v1.5` Counterexample (`research_round258_part2_bge_base_768d_k_scaling.py`)

- **Script:** `research_round258_part2_bge_base_768d_k_scaling.py`
- **Results:** `runs_v3/research_round258_part2_bge_base_768d_k_scaling/results.json` (`MANIFEST.sha256: OK`, `all_ok=true`, `encode_s` recorded, `elapsed_s=188.45`)
- **Results (`scidocs`, `25,657` docs, `768`-d `bge-base-en-v1.5`, `C=50`, `2` seeds):**
  - `K=64` (`p=16, 19`): `build=0.063s`, `10.203 MB`, `3.161 MB (-0.71%)`, `99.26%`, `2.273/3.084 ms`, `432.8 QPS`.
  - `K=128` (`p=32, 32`): `build=0.065s`, `10.399 MB`, `3.183 MB (+0.00%)`, `99.50%`, `2.518/3.652 ms`, `383.8 QPS`.
  - **`K=256` (`p=50, 57`)**: `build=0.078s`, `10.793 MB`, `3.152 MB (-0.98%)`, **`99.92%`**, **`2.117/2.915 ms`**, **`460.7 QPS`**.
- **Conclusion:** Unlike 384-d `all-MiniLM-L6-v2` (where `K=128` won `4/4` corpora), 768-d `bge-base-en-v1.5` **reverses to `K=256`** at matched bytes (`+0.42 pp` retention, `1.20×` higher `QPS`, `20%` lower `p99`). Optimal `K*` is encoder-geometry dependent, not a universal constant.

## Part 3 — Anisotropic 384-d `e5-small-v2` on `scidocs` (`research_round258_part3_e5_small_k_scaling.py`)

- **Script:** `research_round258_part3_e5_small_k_scaling.py`
- **Results:** `runs_v3/research_round258_part3_e5_small_k_scaling/results.json` (`MANIFEST.sha256: OK`, `all_ok=true`, `mu_cos=0.7899`, `sigma_cos=0.0240`, `elapsed_s=82.27`)
- **Results (`scidocs`, `25,657` docs, `384`-d `e5-small-v2`, `C=50`, `2` seeds):**
  - `K=64` (`p=18, 17`): `build=0.035s`, `5.178 MB`, `1.585 MB (-0.52%)`, `96.83%`, `1.595/2.267 ms`, `601.9 QPS`.
  - `K=128` (`p=32, 32`): `build=0.040s`, `5.277 MB`, `1.593 MB (+0.00%)`, **`98.14%`**, `1.695/2.349 ms`, `578.6 QPS`.
  - **`K=256` (`p=53, 56`)**: `build=0.048s`, `5.473 MB`, `1.598 MB (+0.27%)`, `97.94%`, **`1.455/1.844 ms`**, **`671.8 QPS`**.
- **Takeaway (4-encoder `scidocs` matrix):** Both `e5-small-v2` (`384`-d, `μ_cos=0.7899`) and `bge-base-en-v1.5` (`768`-d) achieve lower `p50`/`p99` and higher `QPS` at `K=256`, confirming the shift is driven by encoder geometry/anisotropy rather than dimensionality alone.

## Part 4 — `round258_worker.py` Closing All Worker-Side P0 Findings from Review `1ec9996` (`#1–#7`, `research_round258_part4_v258_correctness.py`)

- **New versioned worker:** `round258_worker.py` (`sha256=1b70ec106461892b6f7d617c4c61a6153dbe5a048ca980084c7002c85f18287a`) — leaves `round241_worker.py` through `round257_worker.py` completely untouched.
- **Script:** `research_round258_part4_v258_correctness.py`
- **Results:** `runs_v3/research_round258_part4_v258_correctness/results.json` (`MANIFEST.sha256: OK`, `all_ok=true`, `elapsed_s=0.187`)
- **Fixes verified:**
  1. **`prop_id` binding (`#1–#2`):** uses `args[6]` (`prop_id`), NOT `args[5]` (`session_id`). Competing `p2` blocked with `checked_prop_id="p2"`, `pending_other=["p1"]`; direct retry of `p1` is **not** blocked by `pending_recovery_required`; recovery converges cleanly (`generations=[1, 2]`, `p1_reservations=1`).
  2. **Per-store serialization + op-specific mutation attribution (`#5–#6`):** `2/8/32` simultaneous writers each produce exactly **`1` winner**, **`0` false mutated losers**, and **`0` false recovery losers** (`0/39`, down from `39/39` in `round257_worker.py`).
  3. **Strict anchored `PRAGMA busy_timeout=<int>` regex (`#7`):** actual PRAGMA clamped to `0`; literal SQL strings containing `"PRAGMA busy_timeout=5000"` and `"busy_timeout=999"` stored unmodified; unrelated callers keep `busy_timeout=3000`.

## Part 5 — Strict Emission Validator, 256 Transitions/Store & Locked Handoff (`#8–#12`, `research_round258_part5_strict_fence_256trans.py`)

- **Script:** `research_round258_part5_strict_fence_256trans.py`
- **Results:** `runs_v3/research_round258_part5_strict_fence_256trans/results.json` (`MANIFEST.sha256: OK`, `all_ok=true`, `elapsed_s=1.06`)
- **Verified results:**
  - `64,000` requests across all **`512` directed `(exec_ep, emit_ep)` transitions** (`256` per store `A`/`B`): `positive_64k: ok=True` (`stale_rankings_caught=8,066`, `unauthorized_transitions_caught=51,879`).
  - **`4/4` negative controls rejected:** `duplicate_doc_ids` (`duplicate_doc_id`), `reversed_ranking` (`stale_or_wrong_ranking`), `all_qid_zero` (`duplicate_request_id`), `stale_reinstated_ranking` (`stale_or_wrong_ranking`).
  - Threaded `auth_lock` held through validation + handoff: **`500/500` handoffs, `0` mismatches**.

## Part 6 — Combined Storage Exhaustion, Restart & Competing Publication (`#14`, `research_round258_part6_combined_exhaustion_restart.py`)

- **Script:** `research_round258_part6_combined_exhaustion_restart.py`
- **Results:** `runs_v3/research_round258_part6_combined_exhaustion_restart/results.json` (`MANIFEST.sha256: OK`, `all_ok=true`, `elapsed_s=0.605`)
- **Verified across 4 fresh child subprocess restarts against `round258_worker.py`:**
  - `storage_exhaustion_raised="database or disk is full"` on `p1` → competing `p2` blocked fail-closed (`pending_recovery_required`, `pending_other=["p1"]`).
  - Recovery #1 repairs `p1` (`rec1_ok=True`); recovery #2 is idempotent (`idempotent_noop=True`); subsequent `p2` commits gen 3 (`ok=True`).
  - Independent serial-history reconstruction (`_validate_storage_v252`): **`ok=True, reasons=[]`**, `generations=[1, 2, 3]`, `reservations=["p0", "p1", "p2"]`.

## Part 7 — Availability & `p99` Under Concurrent Revocation, Reinstatement & Backpressure (`#13`, `research_round258_part7_backpressure_availability.py`)

- **Script:** `research_round258_part7_backpressure_availability.py`
- **Results:** `runs_v3/research_round258_part7_backpressure_availability/results.json` (`MANIFEST.sha256: OK`, `all_ok=true`, `elapsed_s=0.205`)
- **Results (`3,000` req/regime, `4` workers, bounded `queue_max=64`, `auth_lock`-serialized handoff):**
  - `low_churn_2ms` (`26` epochs): `avail=100.000%`, `ref=0`, `ret=66`, `bp=271`, `disc=0`, `p50/p95/p99=0.715/3.028/4.744 ms`, `46,290.8 QPS`.
  - `med_churn_0.5ms` (`58` epochs): `avail=100.000%`, `ref=0`, `ret=133`, `bp=226`, `disc=0`, `p50/p95/p99=0.618/1.983/2.749 ms`, `58,355.0 QPS`.
  - `high_churn_0.1ms` (`78` epochs): `avail=99.900%`, `ref=3`, `ret=183`, `bp=132`, `disc=0`, `p50/p95/p99=0.581/3.411/11.237 ms`, `41,535.3 QPS`.

## Open Gates
- Independent native Windows regression review (`#15`) of `round258_worker.py`, Part 5 (`#8–#12`), Part 6 (`#14`), and Part 7 (`#13`).
- Autonomous permanent writes and shared production serving remain in **shadow mode**.
