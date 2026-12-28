# Research Round 169 Part 2 — Failure/Timeout Propagation (`#5`) & Indexed Outbox Drain Speedup (`#6`)

**Review commit addressed:** `0b3053e` (High items #5 and #6)
**Base commit:** `6ebb643ad8c1eebcdd651b191da8d1ea7d763523`
**Worker:** `round169_worker.py` (unchanged)

## Results — `research_round169_part2.py` (`runs_v3/research_round169_part2/results.json`)
- **#5 Exception & join-timeout propagation:** `join_timeout_detected=True`, drainer exception captured with exact `batch_id=3`, `worker_id=1`.
- **#6 Indexed vs unindexed outbox drain (`5,000` rows):**
  - Unindexed (`SCAN outbox`): `664.58 ms`.
  - Indexed (`idx_outbox_pending` installed directly by `init_outbox_db_v169`): **`165.95 ms`** (**`4.0×` faster**, scaling cleanly as completed history grows).
