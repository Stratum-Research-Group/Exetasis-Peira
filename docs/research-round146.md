# Research Round 146 — Exclusive Reconstruction Intent, Healthy-Fact Guard & Stale Checkpoint Rejection

Addressing review **`c437c03`** Critical items `#1` and `#2` (parent commit **`f9e77d0aa50928967c91fc3c61f03afb75074e3d`**).

## Artifacts & Verification
- **Worker:** `round146_worker.py` (SHA-256: `5d4532634d23e2cd654069aa0cc33d91c93c857ec581c0d4a1ac8c946fcb81ea`)
- **Script:** `research_round146.py` (SHA-256: `dfb795078ac2b01fb4606ef302968a2af619caf8d9c741614bd46dc840af0f53`)
- **Results:** `runs_v3/research_round146/results.json` (SHA-256: `3d393f5bec95885664aa5098872ff538e38c637c7275c2de373c0de8a034e819`)
- **Manifest check:** `sha256sum -c MANIFEST.sha256` -> `results.json: OK`
- **Overall:** `all_ok: true` (script exits non-zero on any failure) — `0.09 s` (`OPENBLAS_NUM_THREADS=2`, Linux)

## Results Summary

### #1 (Critical) — Exclusive Reconstruction Intent & Healthy-Fact Guard
- After interrupting `proof_A` (`0.125`) at `after_recon_idx` (`exit_code: 73`), competing `proof_B` (`0.875`) while `proof_A` was `pending` raised `ValueError` (**`competing_proof_rejected: true`**), leaving `mid_mem0: 0.125`, `mid_eligible: false`.
- Valid retry of `proof_A` completed cleanly (`final_eligible: true`, **`ckpt_version = 3 == journal_count = 3`**).
- Attempting fresh reconstruction on healthy unquarantined `fact 1` raised `ValueError` (**`healthy_fact_rejected: true`**), leaving `fact1_mem: 0.3` untouched.

### #2 (Critical) — Stale Checkpoint Generation Detection
Swapping an older `idx.npz` snapshot back in after `record_store_ckpt_version(stg_p, 3)` caused `retrieve_eligible_top_k` to raise `ValueError` (**`stale_checkpoint_rejected: true`**, `expected_min_version: 3`, `ok: true`).

## Remaining Open Items
- `#3` (Critical): Wire `replaces_prop_id` provenance directly inside worker's proposal commit transaction.
- `#4` (High): Actual masked C INT4 packed top-k edge-case verification.
- `#5` (High): Finer-grained crossover bracket (`160M, 176M, 192M, 208M, 224M, 256M`) and tail-latency analysis.
- `#6` (High): Real-world corpus retrieval under physical memory constraints (pending external corpus staging).
