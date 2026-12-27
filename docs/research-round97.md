# Research Round 97 — Addressing Review Commit `0a35e99`

- **Baseline commit:** `e03cd578809758d4c94969816e9e0c6de6a839e4`
- **Review addressed:** `imf-engineering-review-temp` @ `0a35e99645e3161200a1826ce9d3f103175e26f1`
- **Script:** `research_round97.py`
- **Artifact:** `runs_v3/research_round97/results.json` (`SHA-256: 0268549e96aa704a0bd4986ecf4fa9555d9d79f7410654c7c2609f435699eadd`, verified against `runs_v3/research_round97/MANIFEST.sha256`)
- **Runtime:** `8.08 s` (`exit 0`)
- **Unit tests:** `25/25 OK` (`test_manifold_v1.py` + `test_manifold_v2.py` in `0.272 s`)

## Fixes Applied to `manifold_v2.py`

1. **Checkpoint rollback & concurrent replacement race (`ImmutableIndexStoreV2.save_checkpoint`):**
   - Added a per-canonical-destination lock (`_dest_lock(dest)`) held from snapshot capture through `os.replace(tmp, dest)` so concurrent writers in the same process serialize cleanly.
   - Added a monotonic on-disk version guard before replacing: if an existing checkpoint on disk has `disk_ver > ver`, `save_checkpoint` refuses to roll back and returns `disk_ver`.
2. **Bounded feedback deduplication (`VersionedProvisionalMemoryV2`):**
   - Replaced the unbounded `seen_feedback_ids` set with a per-fact contiguous feedback watermark (`_fb_watermark`) plus a bounded out-of-order window (`_fb_ooo`, configurable `max_feedback_lateness=1024`) and explicit `expired_late_feedback` counter.
   - Preserved `seen_feedback_ids` as a read-only property exposing only the bounded OOO entries, and preserved backward-compatible `load_state` support for older snapshots.

## Verification Results

### Q1 — Checkpoint Rollback & Concurrent Writes (Critical)
- Deterministic `v1` saved first, then stale `v0` attempted from a second `ImmutableIndexStoreV2` instance targeting the same path:
  - `rollback_blocked = True` (`disk_version_after_stale = 1`)
  - `max_score_diff_after_stale = 0.000000` (down from `4.4067254` in `0a35e99`)
- 8-thread `160`-save stress test with `2` concurrent readers:
  - `concurrent_errors = 0/160`, `stray_tmp_files = 0`, `final_reloaded_version = 1`

### Q2 — Bounded Feedback Deduplication (Critical)
- `4` facts × `100,000` rejections **with** `saved_cands` and `indep_target`:
  - `serialized_bytes = 506 B` (down from `989,314 B` in `0a35e99` — **`1,955×` reduction**)
  - `ooo_feedback_ids = 0`
- `200` shuffled out-of-order feedback-only events (`commit_write=False`) + immediate duplicates:
  - `ooo_mismatches_vs_ref = 0`

### Q3 — Write-Policy `2×2×2` Cleanup Matrix (High)
- Parameters: `200` seeds, `120` steps/seed, `d=8`.
- `stale_remaining`: `24,000` (no cleanup) → `12,160` (`acc=1, rej=0, w=0.30`) / `11,840` (`acc=0, rej=1, w=0.30`) → `0` whenever both accept and reject cleanup are enabled (`acc=1, rej=1` or `w=0.00, rej=1`).

### Q4 — Causal Retrieval Gate Pipeline Across Restart (High)
- `gate_enabled`: blocked coupled update (`published=False`, `ver=0`, `restart_max_diff=0.000000`)
- `gate_disabled`: published (`published=True`, `ver=1`, `restart_max_diff=0.000000`)
- `forced_reject`: blocked (`published=False`, `ver=0`, `restart_max_diff=0.000000`)

## Regression Tests Added (`test_manifold_v2.py`)

- `test_checkpoint_monotonic_no_rollback`
- `test_bounded_feedback_watermark_and_ooo`

## Open Note

- On-disk Windows cross-process `os.replace` contention cannot be executed on this Linux host; the per-destination lock guarantees single-process serialization and the on-disk version guard blocks cross-instance rollback.
