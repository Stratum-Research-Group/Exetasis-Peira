# Research Round 251

- **Review baseline:** `9295f1f` (independent Windows review of Round 250)
- **Frozen worker:** `round241_worker.py` (`sha256=11382e6224622a511c2ad833f9a53d2ab990756673922fde030115f1f96f68cc`) — untouched

## Phase A — Consolidated 44-Control Strict Validation Suite (`#1–#6`, `research_round251_phaseA_44controls.py`)

- **Script:** `research_round251_phaseA_44controls.py`
- **Results:** `runs_v3/research_round251_phaseA_44controls/results.json` (`sha256=feae564953ae529636a59f2de8b6d64fc1858e109029e7496a44b3c8d5450faa`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Result:** **`44/44` negative controls rejected** (`12/12` metadata + `32/32` storage); positive controls **and** interleaved repeated-fact delta-vs-cumulative test (`rep_pos=True`) accepted.
- **8 newly closed review `9295f1f` deficiencies:**
  1. `neg_wrong_store_id` — `store_meta.store_id` bound to expected store ID.
  2. `neg_proposal_wrong_session` — `proposals.session_id` bound to expected session ID.
  3. `neg_proposal_target_zeros` — `proposals.target_json` verified against cumulative expected target vector.
  4. `neg_proposal_base_rev_17` — `proposals.expected_base_rev` (strict SQLite `integer`) verified against replayed per-fact revision state.
  5. `neg_proposal_alpha_j_99` — `proposals.alpha_j` verified against analytical α-spending charge.
  6. `neg_res_per_test_alpha_99` — `reservations.per_test_alpha` verified against `family_alpha / split_k`.
  7. `neg_res_split_k_99` — `reservations.split_k` (strict SQLite `integer`) verified against expected `split_k`.
  8. `neg_pub_doc_id_bad` — `publications.doc_id` verified against `f"f{fid}"`.
- **Repeated-fact positive test (`#5`):** interleaved updates `r0(f0, +0.20)`, `r1(f1, +0.30)`, `r2(f0, +0.30 → cum=0.50)` pass full validation with separate `delta_vec` (for `op_sha`) and `cum_target_vec` (for `proposals.target_json` and `publications.record_json.committed_value`).

## Part 2 — Independent Queued Authorization Oracle (`#14`, `research_round251_part2_queued_auth_oracle.py`)

- **Script:** `research_round251_part2_queued_auth_oracle.py`
- **Results:** `runs_v3/research_round251_part2_queued_auth_oracle/results.json` (`sha256=854709ad8487cbd984e3426d689f79c374c2210763caebb4b847a37fe721cb1b`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Result:** **`1,000/1,000`** queued concurrent (`concurrency=4`) SQ4 adaptive responses across **`69` authorization epochs** validated against independently recorded `auth_history[auth_rev]`:
  - `empty_responses=14` (100% revoked epoch → returned `[]`)
  - `short_responses=1` (4-doc authorized epoch → exact authorized subset)
  - `validation_failures=0`
  - `negative_control_caught=True` (injected revoked doc rejected as `revoked_disclosure`)

## Open Gates
- Items `#7–#9`: Bounded SQLite transactions in a versioned worker against competing readers/writers on Windows (`DELETE`/`WAL` deadline distributions & exact post-commit interruption).
- Items `#10–#13` & `#15`: Paired `K=128,256` centroid-count scaling law on `fiqa`/`scidocs`, held-out interpolated equal-byte frontier, unseen-seed fallback stability, causal pre-retrieval routing-loss predictor, and `C=20`-gated 1M distinct real-doc mixed-precision benchmark.
- Autonomous permanent writes and shared production serving remain in **shadow mode**.
