# Research Round 157 (Part 1) — Fail-Closed Missing Digest, Legacy Journal Continuity & Fact-ID Race Audit

Addressing review **`1324d5b`** Critical items `#1`–`#3` (parent commit **`bf07128de4c917b2b269dcb1436148efa0cca0ff`**).

## Artifacts & Verification
- **Worker:** `round157_worker.py` (SHA-256: `3731d0c5bbf48634e4579217590e364f4d70d85f4015cf8fae6e7253aeba4dc2`)
- **Script:** `research_round157.py` (SHA-256: `361556421d4a9fd5e1b008c1708635095d65d2ff58788dea37016ba45c4cee23`)
- **Results:** `runs_v3/research_round157/results.json` (SHA-256: `7119d5becc740c51649474ef3f44a58ab094f9f7cdcf89ef4eedf81ea5099a8a`)
- **Manifest check:** `sha256sum -c MANIFEST.sha256` -> `results.json: OK`
- **Overall:** `all_ok: true` — `2.42 s` (`OPENBLAS_NUM_THREADS=2`, Linux)

## Results Summary

### #1 (Critical) — Independent Payload Validation (`drift_missing`)
- `_drain_pending_reconstructions_v157` now **fails closed** whenever `store_meta['recon_rph:<rkey>']` is missing (rather than checking it only when present).
- **`5 / 5` checks passed:** `after_recon_mem_intact_no_digest`, `after_recon_mem_drift_no_digest`, `after_recon_idx_intact_no_digest`, `after_recon_idx_drift_no_digest` (all refused with zero ledger charge), and `intact_control` (accepted, `0.125`).

### #2 (Critical) — Legacy Journal Continuity (`legacy_gap`)
- `_reconcile_or_verify_base_ckpt` now calls `_verify_legacy_journal_record(pub_p, p_op_id, p_ver, exp_rph, r_fid)` before accepting any legacy Round 154 `status='done'` + leftover `pending_ckpt_intents` fixture.
- **`4 / 4` checks passed:** `intact` recovered cleanly to `[1, 2, 3, 4]` and `0.125`; **`drop_v3`**, **`wrong_ver`**, and **`wrong_payload`** were all strictly refused.

### #3 (Critical) — Fact-ID Audit During Hard-Exit Barrier Races
- Across `45` real `Barrier(3)` multi-process hard-exit races (`15` seeds × `3` boundaries): **`45 / 45` passed**, **`bad_reads = 0`**, strict unsorted **`[1, 2, 3, 4]`**.
- Logged reader outputs: `{'fid_1_sc_0.0': 14, 'fid_0_sc_0.125': 2}` plus `29` transient fail-closed refusals — confirming that score-`0.0` reads are valid orthogonal **`fact 1`** rows returned while **`fact 0`** is safely masked during reconstruction (never corrupted `fact 0`).
