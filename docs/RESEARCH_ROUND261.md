# Research Round 261

- **Review baseline:** `c1fd54b` (independent native Windows review of `9499372`)
- **Prior workers (all untouched):**
  - `round241_worker.py` (`sha256=11382e6224622a511c2ad833f9a53d2ab990756673922fde030115f1f96f68cc`)
  - `round260_worker.py` (`sha256=938576166e91e3376d31a4498c0671fdc7d4cee488133069a01f37e0a698579c`)
- **New versioned worker:** `round261_worker.py` (`sha256=92b395ef6fa6118346f94fb4dda5b630925d3fd2e27bdda6bab4c1c5f77bb486`)

## Phase A — All 3 P0 Findings from Review `c1fd54b` Fixed (`#1–#12`, `research_round261_phaseA_v261_fixes.py`)

- **Script:** `research_round261_phaseA_v261_fixes.py`
- **Results:** `runs_v3/research_round261_phaseA_v261_fixes/results.json` (`MANIFEST.sha256: OK`, `all_ok=true`, `elapsed_s=0.064`)
- **Verified root-cause fixes:**
  1. **Pre-entry immutable conflict rejection (`#1–#7`):** `_precheck_immutable_conflict_v261` checks `proposals` (`session_id`, `fact_id`, `target_rev`, `expected_base_rev`, `x_q_json`, `m_base_json + delta` vs `target_json`) **before** calling `unified_staged_worker_v241` — eliminating the delete-then-restore window completely (`outcome="conflict_rejected_before_inner_worker"`, `mutated=False`, `repair_status="not_needed"`, `pending_digest_untouched=True`, `comp_p2_reason="pending_recovery_required"`, `recovery_ok=True`).
  2. **Byte-for-byte SQL lexer (`#8–#9`):** `_clamp_pragma_script_lexer` tracks single-quoted strings (`'...'` with `''`), double-quoted identifiers (`"..."` with `""`), `--` line comments, and `/* */` block comments, and preserves leading comments verbatim. `bt_script=0`, `bt_paren=0`, `bt_cursor=0`, `multiline_literal_preserved=True`, `unrelated_bt=3000`.
  3. **Minimum availability validator (`#11–#12`):** enforces preregistered `min_availability_pct=95.0`: `pos_99_5` accepted, **`neg_0_0` (`0/1,000`) and `neg_94_0` rejected** with `reason="below_min_availability"`.

## Part 2 — Three-Way Race, Concurrent Lock Reclamation & Strict Provenance (`#5, #7, #10, #13–#15`, `research_round261_part2_batchAB_controls.py`)

- **Script:** `research_round261_part2_batchAB_controls.py`
- **Results:** `runs_v3/research_round261_part2_batchAB_controls/results.json` (`MANIFEST.sha256: OK`, `all_ok=true`, `elapsed_s=0.151`)
- **Verified results:**
  - `three_way_publication_race`: `orig_p1_ok=True`, `generations=[1, 2]`, `digest_invariant_ok=True`, `conflict_reason="immutable_conflict"`, `competing_reason="pending_recovery_required"`.
  - `concurrent_lock_reclamation`: `16` concurrent waiters (`acquired=9`, `timed_out=7`), **`retained_locks=0`**.
  - `strict_response_provenance`: `pos=True`, **`8/8` negative controls rejected** (`float_doc_id`, `bool_doc_id`, `dup_doc_id`, `oor_doc_id`, `wrong_mem_ver`, `wrong_fact_revs`, `wrong_store`, `bool_auth_rev`).

## Open Gates
- Independent native Windows verification of `round261_worker.py` and Part 2.
- Remaining items in the 50-point Round 261 research programme (`#16–#50`).
- Autonomous permanent writes and shared production serving remain in **shadow mode**.
