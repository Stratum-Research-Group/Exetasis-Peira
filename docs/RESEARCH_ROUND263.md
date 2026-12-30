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

## Open Gates
- Independent native Windows verification of `round263_worker.py` (`Phase A`).
- Remaining items in the 50-point Round 263 programme (`#6–#8, #10, #13–#15, #18–#50`).
- Autonomous permanent writes and shared production serving remain in **shadow mode**.
