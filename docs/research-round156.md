# Research Round 156 (Part 1) — Pending Repair Payload Binding & Legacy Round 154 Recovery

Addressing review **`10c511e`** Critical items `#1`–`#2` (parent commit **`e158f64f01e9f9af4c15c8b72a792746cf7326ae`**).

## Artifacts & Verification
- **Worker:** `round156_worker.py` (SHA-256: `439d9c58e7b77cc797b9cb928220699e1f3f0a6fc5f851f944cdd826396fe3fd`)
- **Script:** `research_round156.py` (SHA-256: `ed889ed3578d1578c5f488d402e0d8209275dee66a7d3dcd0e7a5971c01871d6`)
- **Results:** `runs_v3/research_round156/results.json` (SHA-256: `38c4e38045917a07707f134bedce50783a2781c006d0044c517ac50f704cc9ed`)
- **Manifest check:** `sha256sum -c MANIFEST.sha256` -> `results.json: OK`
- **Overall:** `all_ok: true` — `0.29 s` (`OPENBLAS_NUM_THREADS=2`, Linux)

## Results Summary

### #1 (Critical) — Bind Pending Repairs to Their Original Canonical Payload
- `reconstruct_origin_verified_v156` persists `store_meta['recon_rph:<rkey>'] = sha256(origin_arr.tobytes() + proof_hash)` atomically inside the creation transaction.
- `_drain_pending_reconstructions_v156` recomputes both `exp_rkey` (binding `session_id`, `fact_id`, `proof_hash`) and `rph` and cross-checks them against `recon_rph:<rkey>` and `st._committed_keys[rkey][1]` **before** touching memory, index, or journal.
- **`5 / 5` checks passed:** `tampered_origin_after_recon_mem`, `control_after_recon_mem`, `tampered_origin_after_recon_idx`, `control_after_recon_idx`, `tampered_proof_hash` (all tampered cases refused before ledger charge; unchanged controls recovered to `[1, 2, 3, 4]` and `0.125`).

### #2 (Critical) — Recover Legacy Round 154 Completed-Plus-Pending-Intent Fixtures
- `_reconcile_or_verify_base_ckpt` now accepts a leftover `pending_ckpt_intents` row referencing a `status='done'` reconstruction **only** when `rkey`, `proof_hash`, canonical payload hash, checkpoint key/version, and file digest all agree.
- **`legacy_valid_recovered = true`** (two idempotent retries + fresh writer reached `v4` with strict `[1, 2, 3, 4]`, `pending_intents = 0`, `0.125`).
- **`legacy_mismatch_refused = true`** (altered `origin_json` strictly rejected).
