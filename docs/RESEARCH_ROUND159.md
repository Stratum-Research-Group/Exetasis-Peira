# Research Round 159 — Legacy Journal Cross-Validation, Independent Replay, 150-Schedule Hard-Exit Availability & Recall Norm Audit

**Review commit addressed:** `de568c4` (Round 158 interim review)
**Base commit:** `cd258f7ebd6ed25c13252871c30b06ae96de1aa4`
**Worker:** `round159_worker.py` (extends `round158_worker.py`)
**Keep autonomous permanent writes in shadow mode.**

## Changes in `round159_worker.py`
1. **Strict `publications` journal cross-validation (`#1` & `#2`, `de568c4`):**
   - `_verify_legacy_journal_record` now queries the named `publications` table directly instead of scanning arbitrary tables.
   - Requires `len(rows) == exp_ver` and exact contiguous `[1..exp_ver]` in insertion order (catches unexplained suffixes such as `legacy_extra`).
   - Cross-checks SQL columns (`session_id`, `idempotency_key`, `fid`, `vid`, `version`, `payload_hash`) against JSON fields on **every** row (catches `legacy_fid`, `legacy_session`, `legacy_column`, and payload-hash drift).
   - Cross-checks `exp_sid` and `exp_proof_hash` on the target reconstruction row and independently recomputes `sha256(verified_origin + proof_hash) == exp_rph`.
2. **Replayable publication records (`#3`, `de568c4`):**
   - Ordinary `PublicationJournal.record_once` records now persist `"committed_value": [float(v) for v in target.tolist()]` so state can be rebuilt purely from `initial_state + publications` without reading live memory or index.
3. **Aliases:** Added `unified_staged_worker_v159` and `reconstruct_origin_verified_v159`.

## Results

### Part 1 — `research_round159.py` (`runs_v3/research_round159/results.json`)
- **Legacy & drift matrix (`13/13` passed):**
  - `before`, `after`, `legacy`: recovered cleanly, `intent_remaining=0`, journal versions `[1, 2, 3, 4]`.
  - `drift`, `drift_mem`, `drift_missing`: blocked (`intent_remaining=0`, no unverified write).
  - `legacy_gap`, `legacy_middle`, `legacy_column`, `legacy_origin`, `legacy_fid`, `legacy_session`, `legacy_extra`: **all 7 blocked**, `intent_remaining=1` preserved, zero unverified writes accepted.
- **Independent 1,000-op persistent replay across 10 `os.fork()` restarts:**
  - `accepted=900`, `explicit_rejections=100`, `deferrals=0`, `unexpected_exceptions=0`.
  - All 10 restart checkpoints matched live memory & index from `initial_state + publications` JSON alone.
  - Positive control (matching `+0.5` damage injected into **both** live memory and live index): detected (`diff=0.5`).

### Part 2 — `research_round159_part2.py` (`runs_v3/research_round159_part2/results.json`)
- **Item #4 — 150-schedule hard-exit availability matrix** (`30 × 5` boundaries: `before_ckpt_replace`, `before_ckpt_meta`, `after_stage_saved`, `after_idx_save`, `after_journal`):
  - `0` unverified reads across all 3 modes.
  - `immediate_refusal`: `120` verified, `30` refused, `p50=0.997 ms`, `p95=1.253 ms`.
  - `bounded_retry`: `150/150` verified, `0` refused, `p50=6.38 ms`, `p95=10.699 ms`.
  - `pinned_snapshot`: `0` verified, `150` refused (fail-closed because `retrieve_eligible_top_k` checks checkpoint digest against live `store_meta`; true pinned reads require pinning the `(checkpoint, store_meta)` pair together).
- **Item #8 — Recall norm preservation & authorization leakage control:**
  - Cosine renormalization discarded `λ` scaling (`0` winner changes across all `λ ∈ {0.5, 0.8, 0.9, 1.0}`).
  - Dot-product scoring preserved monotonic `λ` control.
  - Separate authorization mask prevented a zero-score unauthorized row from outranking a negative-score authorized row (`auth_leakage_control.ok=True`).

### Unit Tests
- `tests/` discovery: **47/47 OK** (`6.160s`).
