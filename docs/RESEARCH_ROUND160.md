# Research Round 160 — Hash-Chained Per-Event Replay, Genuine Pinned Snapshots, 450-Run Fair Availability & Signed-Score Restoration

**Review commit addressed:** `a3adae8` (Round 159 + Round 158 Part 3 review)
**Base commit:** `ba166d286242131bccc6d81bb2d54ef099dc18da`
**Worker:** `round160_worker.py` (extends `round159_worker.py`)
**Keep autonomous permanent writes in shadow mode.**

## Changes in `round160_worker.py`
1. **Hash-chained per-event commitment & strict replay verifier (`#1`, `a3adae8`):**
   - Ordinary `PublicationJournal.record_once` records now validate `ndim == 1`, exact shape, and finiteness before persisting `dtype`, `shape`, `value_sha256`, `prev_event_hash`, and `event_hash`.
   - `verify_and_replay_events_v160` validates every single event in insertion order before mutating rebuilt state — rejecting scalars, wrong-length lists, non-numeric/nonfinite values, SQL/JSON drift, `value_sha256` mismatches, and broken `prev_event_hash` chains on the **first** inconsistent event even when a later write overwrites that same fact.
2. **Consistent pinned-snapshot bundle (`#4`, `a3adae8`):**
   - `capture_pinned_snapshot_v160` atomically copies `(ckpt.npz, ckpt.npz.meta.json, state.sqlite)` plus `pin_manifest.json` under the store lock.
   - `retrieve_pinned_snapshot_v160` verifies all three bundle digests, runs full `retrieve_eligible_top_k` integrity checks, and filters out any fact revoked in live `row_eligibility` (zero resurrection of revoked knowledge).
3. **Aliases:** Added `unified_staged_worker_v160` and `reconstruct_origin_verified_v160`.

## Results

### Part 1 — `research_round160.py` (`runs_v3/research_round160/results.json`)
- **#1 Per-event validation (`9/9` passed):**
  - `intact_0.3_to_0.6` passed.
  - All 8 fault controls rejected before assignment: `hidden_edit_0.3_to_0.8_under_0.6`, `scalar_payload`, `single_elem_broadcast`, `short_vector`, `oversized_vector`, `nan_payload`, `inf_payload`, and `broken_chain_hash`.
- **#2 1,000-op chained persistent replay across 10 `os.fork()` restarts:**
  - `accepted=900`, `explicit_rejections=100`, `deferrals=0`, `unexpected_exceptions=0`.
  - All 10 restart checkpoints passed full hash-chain + live memory/index verification.
  - Dual-damage positive control (`+0.5` in **both** live memory and index): detected.
- **#3 Reader-content checker:** `good` passed; `empty`, `stale`, `wrong_score`, and `unauthorized` all caught.
- **#4 Pinned snapshot bundle:** `unchanged_pin=True`, `generation_separation=True` (pin reads v1 `0.3`, live reads v2 `0.6`), `no_resurrection_after_revocation=True`, `missing_sidecar_refused=True`.

### Part 2 — `research_round160_part2.py` (`runs_v3/research_round160_part2/results.json`)
- **#5 Fair barrier-synchronized availability (`450` independent runs: `3 modes × 5 boundaries × 30 seeds`, `Barrier(3)`):**
  - `bad_content=0`, `unfinished=0`, `bad_journal_orders=0` across all 450 runs.
  - `immediate_refusal`: `138` verified, `12` refused, `p50=10.964 ms`, `p95=21.922 ms`, `p99=24.314 ms`.
  - `bounded_retry`: `150/150` verified, `0` refused, `p50=10.838 ms`, `p95=23.907 ms`, `p99=28.3 ms`.
  - `pinned_snapshot`: `150/150` verified, `0` refused, `p50=2.117 ms`, `p95=3.016 ms`, `p99=3.858 ms` (~7.3× lower p99 than `bounded_retry`).
- **#7 Signed-score restoration:**
  - Confirmed multiplicative scaling inverts negative scores (`0.8 × −0.30 = −0.24 > −0.30`).
  - Calibrated additive penalty `cos − c` preserves negative-score ordering (`−0.30 − 0.05 = −0.35 < −0.30`) and stays within the 1% retention-loss budget across `c ∈ {0.0, 0.02, 0.05, 0.10}`.

### Unit Tests
- `tests/` discovery: **47/47 OK** (`6.642s`).
