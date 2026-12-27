# Research Round 151 (Part 1) — Base Checkpoint Validation Before Every Mutation & File/Metadata Boundary Recovery

Addressing review **`6fe34ff`** Critical items `#1`–`#2` (parent commit **`9b17ded9ec1e2d1ea0fe6625489fcb85633c25e1`**).

## Artifacts & Verification
- **Worker:** `round151_worker.py` (SHA-256 recorded in `runs_v3/research_round151/results.json`)
- **Script:** `research_round151.py` (SHA-256 recorded in `runs_v3/research_round151/results.json`)
- **Results:** `runs_v3/research_round151/results.json` (SHA-256: `00cb23d3c92b73c35a81d8b06cae4f8a0fa1737e9a999a69f08f3889cb1c2e03`)
- **Manifest check:** `sha256sum -c MANIFEST.sha256` -> `results.json: OK`
- **Overall:** `all_ok: true` — `0.22 s` (`OPENBLAS_NUM_THREADS=2`, Linux)

## Results Summary

### #1 (Critical) — Base Checkpoint Validation Before Every Mutation
- Added `_reconcile_or_verify_base_ckpt(ck_p, stg_p)` at entry to **both** `unified_staged_worker_v151` and `reconstruct_origin_verified_v151` (inside the cross-process `.tx` lock, **before** draining pending work, opening mutation paths, or charging the risk ledger).
- After substituting forged `0.875` for `0.425` on fact `0` at version `4`:
  - `valid_control_accepted = true` (prior unchanged write to fact `2`)
  - `replay_rejected = true`
  - `unrelated_fact2_write_rejected = true`
  - `recon_rejected = true`
  - `reader_still_rejected = true`
  - `no_charge_no_proposal = true`

### #2 (Critical) — Recovery Between Checkpoint File Replacement & Metadata Publication
- `_drain_pending_owned_v140` now saves to `<ck_p>.pending_tmp`, computes `next_sha`, persists `(op_id, next_ver, next_sha)` in SQLite `pending_ckpt_intents`, and **only then** calls `os.replace(tmp_ck, ck_p)` → `record_store_ckpt_state(...)` → `_clear_pending_ckpt_intent(...)`.
- On recovery, `_reconcile_or_verify_base_ckpt` promotes `store_meta` **only** when the live file matches the independently persisted `(next_ver, next_sha)` — any foreign file even at the **expected next version** is rejected.
- `before_ckpt_replace`: passed double retry (`0.425`, 1 link, 1 charge, matching digest).
- `before_ckpt_meta`: passed double retry **and** `forged_next_ver_rejected = true`.
