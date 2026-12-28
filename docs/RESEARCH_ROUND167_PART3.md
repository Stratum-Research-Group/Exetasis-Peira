# Research Round 167 Part 3 — 10,000-Op Exact-Once Concurrent Outbox Soak (`#5`)

**Review commit addressed:** `adec0fc` (High item #5 — 10k soak with validate-before-mutation & concurrent draining)
**Base commit:** `cfc7ffc906b6260d5c043c62afb6f0f9615ac6e3`
**Worker:** `round167_worker.py` (unchanged)

## Results — `research_round167_part3.py` (`runs_v3/research_round167_part3/results.json`)
- **Operations:** `10,000` drained by `4` concurrent `Barrier(4)` drainers per batch.
- **Latency:** `write_and_drain_ms=6754.4 ms` (vs serial R166 baseline `2983.5 ms`), strict `replay_ms=131.7 ms`.
- **Integrity:** `unique_source_seqs=10000`, `pending_left=0`, `retries_noop=100`, `invalid_rejected=50`, `injected_child_failure_detected=True`, `max_val_diff=0.0`, `db_mb=5.08 MB`.
