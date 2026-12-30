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

## Open Gates
- Independent native Windows verification of `round257_worker.py` (`#1–#8`) and Part 2 (`#9–#11`).
- Round 257 remaining research items (`#12`, `#13`, `#15`).
- Autonomous permanent writes and shared production serving remain in **shadow mode**.
