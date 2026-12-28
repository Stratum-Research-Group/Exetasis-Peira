# Research Round 172 Part 4 — Parent-Observed Failure Propagation (`#5`) & Flat-Latency Indexed 10k Decile Soak (`#6`)

**Review commit addressed:** `8a2a066` (High items #5 and #6)
**Base commit:** `10f58463249d2f5709a37e4a4a1b7f65ac699147`
**Worker:** `round172_worker.py` (unchanged)

## Results — `research_round172_part4.py` (`runs_v3/research_round172_part4/results.json`)
- **#5 Parent-observed failures:**
  - Real drainer exception while 3 peers finish queue: parent observed **`rc=42`**, attributed `batch_id=1, worker_id=2`, clean restart drained **`0`** duplicates, replay verified `[2, 2, 2, 2]`.
  - Real join timeout: parent observed **`rc=43`**, attributed `batch_id=2, worker_id=0`.
- **#6 Indexed 10,000-op decile soak (`idx_outbox_pending`, `journal_mode=wal`, `synchronous=2`):**
  - `enqueue_total_ms=2769.11 ms`, `drain_total_ms=373.67 ms`, `db_mb=5.08 MB`, `max_val_diff=0.0`.
  - Per-decile drain latency (ms): `[34.66, 35.64, 36.78, 36.82, 37.04, 36.93, 44.73, 37.72, 37.01, 36.34]` — **flat O(1) scaling** (decile 10 matches decile 1 within `1.68 ms`).
