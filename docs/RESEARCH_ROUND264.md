# Research Round 264

- **Review baseline:** `9866f1d` (independent native Windows review of `957c6ff`).
- **Prior workers (all untouched):** `round241_worker.py` through `round263_worker.py` (`fc722ef6fd2f2853ee7cbe9c6f202ec62df3ac87c73b1d3a25dd821821e8fddc`).
- **New versioned worker:** `round264_worker.py` (`sha256=699ff93ca7cba6fa4ca0f7c6424be64380728b7b63312a8858b39fe527c24e94`).

## Phase A & B — All 5 Defects from Windows Review `9866f1d` Fixed (`#1–#8, #11–#14, #16–#17`)

- **Script:** `research_round264_phaseA_fixes.py`
- **Results:** `runs_v3/research_round264_phaseA_fixes/results.json` (`MANIFEST.sha256: OK`, `all_ok=true`, `elapsed_s=0.123`)
- **Verified fixes:**
  1. **Authoritative dimension validation (`#1–#4`):** `delta_len_1`, `delta_len_3`, `xq_len_1`, and `xq_len_5` are ALL rejected pre-entry (`invalid_vector_dimension_*`, `mutated=False`, `requires_recovery=False`, pending state untouched); subsequent valid write `p1` commits immediately (`subsequent_valid_write_ok=True`).
  2. **Authoritative stranded-generation detector (`#11–#14`):** `detect_stranded_generation_v264` reads real `stg.db:store_meta` `op_ledger_json` & `op_receipt_ledger_json` and reconciles against `proposals WHERE status='committed'`. Passes baseline; catches missing op ledger, missing receipt ledger, both missing, AND tampered receipt content with valid key.
  3. **Malformed / empty stored `target_json` (`#7–#8`):** `""`, `"   "`, and `"{bad"` all return structured `reason="malformed_proposal_record"` (no unhandled `JSONDecodeError`).
  4. **SQLite connection-shortcut cursor clamping (`#16–#17`):** `_LexerZeroBusyConnV264` routes `execute`, `executemany`, and `executescript` through `self.cursor(_LexerZeroBusyCursorV264)`. Verified `0 ms` busy timeout on all 3 shortcut-returned cursors; unrelated connection stays `3000 ms`.
  5. **Exact IEEE-754 byte identity (`#5–#6`):** `_exact_f64_equal` compares `shape`, `dtype`, and `tobytes()` (distinguishing `+0.0` vs `-0.0`).

## Open Gates
- Independent native Windows verification of `round264_worker.py`.
- Remaining Round 264 items: Batch C full-coverage timed-output GPU validation (`#21–#30`), Batch D symmetrical retry & queue economics (`#31–#40`), Batch E fresh 598-query NQ confirmation (`#41–#50`).
- Autonomous permanent writes and shared production serving remain in **shadow mode**.
