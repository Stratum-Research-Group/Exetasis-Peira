# Research Round 144 — Immutable Reconstruction Intent, Concurrent Snapshot Locking & Metadata Rejection

Addressing review **`912515a`** Critical items `#1`, `#2`, `#3`, and High item `#5` (parent commit **`3e4c6cd80c6d803ac62878809b4d611b5c55470c`**).

## Artifacts & Verification
- **Worker:** `round144_worker.py` (SHA-256: `893268f2f6a3fd8d15993bf23bf435bc4cbd504d51e458a334103822e4a2fe56`)
- **Script:** `research_round144.py` (SHA-256: `731e8e7b62b80e15f75ee9ce60fffaabce2cec44dc78e7c7e9421d746f6c47f3`)
- **Results:** `runs_v3/research_round144/results.json` (SHA-256: `ce33fbad9b521d9370f76b176c9f8af39e216f50c2581ce88f8c5a4b0208c234`)
- **Manifest check:** `sha256sum -c MANIFEST.sha256` -> `results.json: OK`
- **Overall:** `all_ok: true` (script exits non-zero on any failure) — `0.61 s` (`OPENBLAS_NUM_THREADS=2`, Linux)

## Results Summary

### #1 (Critical) — Immutable Reconstruction Intent & Payload Verification
`reconstruct_origin_verified_v144` checks **both** `proof_hash` and saved `origin_json` on retry (whether `pending` or `done`) **before** touching `mem.json`, `idx.npz`, or `row_eligibility`.
- Crash at `after_recon_idx` (`exit_code: 73`) followed by conflicting `0.875` retry under the same `proof_hash`: **`conflict_rejected: true`**, `mid_mem0: 0.125`, `mid_idx0: 0.125`, `mid_eligible: false`.
- Subsequent valid `0.125` retry: `final_mem0: 0.125`, `final_eligible: true`, **`ckpt_version = 3 == journal_count = 3`** (`ok: true`).

### #2 (Critical) — Consistent Snapshot Locking for Concurrent Readers
Both `retrieve_eligible_top_k` and `reconstruct_origin_verified_v144` serialize on the `.tx` lock.
- **`20` concurrent forked reader runs during repair:** **`stale_seen = 0 / 20`** (`ok: true`).

### #3 (Critical) — Rejection of Missing DB or Mismatched Session
- Missing `stg_p`: **`FileNotFoundError`** raised (`missing_db_raised: true`).
- Wrong `session_id`: **`ValueError`** raised (`wrong_session_raised: true`, `ok: true`).

### #5 (High) — Heavily Quarantined Small Index (`N=10`, `8` Ineligible, `k=5`)
- Returned cleanly: `[{"fact_id": 1, "score": 2.0}, {"fact_id": 0, "score": 1.0}]` (`ok: true`).

## Remaining Open Items
- `#4` (High): Transactional replacement provenance inside `round144_worker` itself.
- `#6` (High): Retrieval under equal enforced physical memory limits (cgroup `memory.max` / `rlimit`).
