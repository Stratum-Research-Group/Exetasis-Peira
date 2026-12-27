# Research Round 155 (Part 1) — Atomic Completion+Cleanup & Strict Unsorted Journal Insertion Order `[1, 2, 3, 4]`

Addressing review **`cdfe3b2`** Critical items `#1`–`#3` (parent commit **`fe88b394925f6a6383bbc04633f3720c3db9d7f4`**).

## Artifacts & Verification
- **Worker:** `round155_worker.py` (SHA-256: `582740a1e1f239d204738310bbd494640f50ebd9ffd6ae2aa987d2aafd1253f0`)
- **Script:** `research_round155.py` (SHA-256: `b599e3b5ee2f43bb9ea602a92a01de12fec38a683e002ff0eb23747afd23620c`)
- **Results:** `runs_v3/research_round155/results.json` (SHA-256: `a1b55ab17906cb49a8fdbb74c8a0b68c41e953fec5a427cfcb18b6a2b37b43e3`)
- **Manifest check:** `sha256sum -c MANIFEST.sha256` -> `results.json: OK`
- **Overall:** `all_ok: true` — `1.47 s` (`OPENBLAS_NUM_THREADS=2`, Linux)

## Results Summary

### #1 (Critical) — Atomic Completion and Intent Deletion
- `reconstruct_origin_verified_v155` and `_drain_pending_reconstructions_v155` now execute `DELETE FROM pending_ckpt_intents WHERE id=1 AND op_id=?` inside the **exact same `with conn:` SQLite transaction** as `store_meta`, `row_eligibility`, and `origin_reconstructions.status='done'`, eliminating the post-commit cleanup crash window.

### #2 (Critical) — Strict Unsorted Journal Insertion Order (`ORDER BY rowid ASC`)
- `unified_staged_worker_v155` drains any pending `origin_reconstructions` row (publishing its `pub.db` record at its assigned version `st._committed_keys[rkey][0]`) **before** any unrelated writer can advance the store generation.
- **`repair_first`:** unsorted insertion order **`[1, 2, 3, 4]`**, `pending_intents = 0`, `top1_score = 0.125`, `ok = true`.
- **`writer_first`:** unsorted insertion order **`[1, 2, 3, 4]`**, `pending_intents = 0`, `top1_score = 0.125`, `ok = true`.

### #3 (Critical) — 30 Randomized Recovery Schedules (Checked Unsorted)
- Across `10` schedules × `3` boundaries (`after_recon_mem`, `after_recon_idx`, `after_recon_journal`) mixing unrelated writes, double retries, and public reads: **`30 / 30` passed** with exact **unsorted** insertion order **`[1, 2, 3, 4]`**, `pending_intents = 0`, and `top1_score = 0.125`.
