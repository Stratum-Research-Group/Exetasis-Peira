# Research Round 247

- **Review baseline:** `0f7c539` (independent native Windows review of Round 246 through `5ea26b9`)
- **Frozen worker:** `round241_worker.py` (`sha256=11382e6224622a511c2ad833f9a53d2ab990756673922fde030115f1f96f68cc`) — untouched

## Phase A — Consolidated 26-Control Strict Validation Suite (`#1`–`#7`, `research_round247_phaseA_26controls.py`)

- **Script:** `research_round247_phaseA_26controls.py`
- **Results:** `runs_v3/research_round247_phaseA_26controls/results.json` (`sha256=b1f4b42fa1d471a5480550d1215b189758cbf4e33d921c8aa05805f6751fa496`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Positive control:** accepted (`ok=True`).
- **Negative controls:** **`26/26` rejected** (`12/12` metadata + `14/14` storage):
  - `12` malformed metadata controls (`True`, `1.0`, `-1`, `"1"` × `ckpt_version`, `journal_len`, `auth_rev`)
  - `8` prior financial/storage controls (`+0.001` bump, extra reservation, missing `p1`, wrong session, same-total swap, deleted pub gen 2, changed res `payload_hash`, emptied both receipt ledgers)
  - **`6` new review `0f7c539` controls (ALL rejected):**
    1. Deleted proposal `p1` (`proposal_set_mismatch`)
    2. Both receipt copies changed to `ckpt_version=99` (`receipt_gen_mismatch`)
    3. Both receipt copies changed `op_sha` (`receipt_op_sha_mismatch`)
    4. Publication `fid` changed to `99` (`journal_fact_id_mismatch`)
    5. Journal `version` changed to `2.5` (`invalid_journal_version_type`)
    6. Reservation `family_alpha` changed to textual `'NaN'` (`nonfinite_or_nonnumeric_charge`)

## Open Gates
- Independent native Windows confirmation of Round 247 Phase A (`#1`–`#7`) + prior open Windows SQLite deadline/commit items.
- Autonomous permanent writes and shared production serving remain in **shadow mode**.
