# Research Round 150 (Part 1) — Checkpoint Replay Integrity, Predecessor Binding & Sparse Bounded Top-k

Addressing review **`57a4077`** Critical items `#1`–`#2` and High item `#3` (parent commit **`60f6897a9904e443bc7c4dee0002f99470c97b61`**).

## Artifacts & Verification
- **Worker:** `round150_worker.py` (SHA-256: `2cc3a809bd86fd723cca1c62e8beff4cf062560655b3fb25e7fa7949ef3cfb1e`)
- **Script:** `research_round150.py` (SHA-256: `937ac01ddd83603f3cd7659e25d29810b6d7f36300c6b52f2a200c215cd7f8b9`)
- **Results:** `runs_v3/research_round150/results.json` (SHA-256: `f0e900151bc8e195e6702878643dfccb4aa1154cd02e20ef1d8860a2b0315ae7`)
- **Manifest check:** `sha256sum -c MANIFEST.sha256` -> `results.json: OK`
- **Overall:** `all_ok: true` — `0.34 s` (`OPENBLAS_NUM_THREADS=2`, Linux)

## Results Summary

### #1 (Critical) — Independent Checkpoint Identity Verification Before Replay
- `round150_worker.py` records `store_meta.ckpt_sha256` immediately after its **own** `st.save_checkpoint(ck_p)` inside `_drain_pending_owned_v140` (before `after_idx_save`), and replaces the replay-time `record_store_ckpt_state` call with `verify_store_ckpt_state(ck_p, stg_p, version)`. Replay **never** overwrites `ckpt_sha256`.
- **Legitimate crash recovery (`after_stage_saved`, `after_idx_save`, `after_journal`):** `3 / 3` passed double retry with matching digest, `fact 0 = 0.425`, and zero duplicate spend.
- **Substitution checks (forged `0.875` replacing `0.425`):**
  - `same_ver_reader_pre_rejected = true`
  - `same_ver_replay_rejected = true`
  - `same_ver_reader_post_rejected = true`
  - `older_ver_replay_rejected = true`
  - `newer_ver_replay_rejected = true`
  - `restored_genuine_ok = true`

### #2 (Critical) — Immutable Predecessor Bound to Request Identity
- `replaces_prop_id` is now hashed into `policy_hash` on creation and strictly matched against `replacement_links.replaces_prop_id` on every subsequent call (`existing is not None`) before replay, resumption, or stale/reject return.
- `acc_changed_rejected = true`, `acc_omitted_rejected = true`, `acc_exact_idempotent = true`, `acc_no_extra_charge = true`, `rej_added_pred_rejected = true`, `rej_no_extra_charge = true`.

### #3 (High) — Production Unified Bounded Sparse-Mask Top-k Selector
- Added `unified_bounded_eligible_topk_v150`: filters eligible IDs **before** seed selection, returns empty on `0` eligible rows, scores all eligible rows directly when `eligible <= k`, uses row-wise FP64 dot products for deterministic tie-breaking, and scales upper-bound tolerance with `max(1.0, abs(B), ||q||_2)`.
- Crossed `k in {1, 4, 5, 16}` × `eligible in {0, 1, 2, 3, 4, 5, 10, 50}` × `scale in {0.1, 1.0, 3.5, 100.0}` with intentional ties: **`128 / 128` exact ordered FP64 matches** (`empty: 16`, `score_all_le_k: 64`, `bounded_certified: 48`).
