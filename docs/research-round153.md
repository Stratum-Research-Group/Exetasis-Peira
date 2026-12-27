# Research Round 153 (Part 1) — Reconstruction Crash Recovery, Fail-Closed Identity & Competing Paths

Addressing review **`5e3d7bf`** Critical items `#1`–`#3` (parent commit **`79f7e09187dfcda304ce0e48da8608d865ecde00`**).

## Artifacts & Verification
- **Worker:** `round153_worker.py` (SHA-256: `951862f5090cf9a43d9cc00d2716a4a897d4001f12c5c5f1cdb336e576bed980`)
- **Script:** `research_round153.py` (SHA-256: `7063668528eca0ee516c7ea375308f0d2f79a00961ce60b575c652d4a87719dc`)
- **Results:** `runs_v3/research_round153/results.json` (SHA-256: `55d6c757cae4d2acdde363e6437087176ee9cf1492a5d7eb18e330023b3a2a49`)
- **Manifest check:** `sha256sum -c MANIFEST.sha256` -> `results.json: OK`
- **Overall:** `all_ok: true` — `1.26 s` (`OPENBLAS_NUM_THREADS=2`, Linux)

## Results Summary

### #1 (Critical) — Reconstruction Recovery After Memory, Index & Journal Exits
- `reconstruct_origin_verified_v153` now saves its checkpoint to `<ck_p>.pending_tmp`, computes `next_sha`, persists `(rkey, next_ver, next_sha)` in SQLite `pending_ckpt_intents`, replaces `ck_p` via `os.replace`, and clears the intent after the completion transaction commits.
- **`30 / 30` passed** (`after_recon_mem: 10/10`, `after_recon_idx: 10/10`, `after_recon_journal: 10/10`), conflicting proof rejected, double retry idempotent, matching `ckpt_sha256`, and public reader serving `fact 0 = 0.125`.

### #2 (Critical) — Require Complete Identity on an Established Store
- Both `_reconcile_or_verify_base_ckpt` and `retrieve_eligible_top_k` now fail closed whenever `ckpt_version`, `ckpt_sha256`, or both are missing on an established store (`actual_ver > 0` or existing proposals/reconstructions), unless a matching `pending_ckpt_intents` row reconciles them.
- **`6 / 6` cases passed** (`drop_sha`, `drop_ver`, `drop_both` × intact/substituted): read, replay, unrelated fact-2 write, and reconstruction all refused with zero ledger charge. Separate first-initialization control passed (`first_init_ok = true`).

### #3 (Critical) — Competing Recovery Paths
- Interrupted repair at `after_recon_idx`, followed by an unrelated fact-2 write, first exact repair retry, second idempotent retry, and public read: **`ok = true`** (`has_pending_intents = 0`, `top1_score = 0.125`, matching `ckpt_sha256`).

## Remaining Items from Review `5e3d7bf`
- `#4` (High): 10 randomized paired launches across all 1,000 queries (`FP32`, scalar `INT8`, `AVX2`, `AVX-512`) with launch-level bootstrap CIs.
- `#5` (High): Exact top-five with 8 seeds + separate FP dot-product rounding bound vs fixed `1e-5` padding.
- `#6` (High): Actual probe-driven precision selector with break-even query volume `ceil(C/s)` and additional labelled query domain.
