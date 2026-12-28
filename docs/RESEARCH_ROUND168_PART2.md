# Research Round 168 Part 2 — Staged Worker-to-Outbox Recovery (`#4`) & Outbox Partial-Index Query Plan (`#6`)

**Review commit addressed:** `69f574c` (Critical item #4, High item #6)
**Base commit:** `73526380a5e023f6cb3f06c859af4bf427ebcb45`
**Worker:** `round168_worker.py` (unchanged)

## Results — `research_round168_part2.py` (`runs_v3/research_round168_part2/results.json`)
- **#4 Staged worker-to-outbox recovery:** crashed right after `after_journal` (`rc=73`), recovered `op1` (`0.30`), published `op2` (`0.60`), drained twice (`d1=2, d2=0`) → `jvers=[1, 2]`, `revs=[2, 0, 0, 0]`, `(mem, idx, replay) = (0.60, 0.60, 0.60)`.
- **#6 Outbox query plan (`EXPLAIN QUERY PLAN`):**
  - Before partial index: `['SCAN outbox']` (scans completed rows as history grows).
  - After `CREATE INDEX idx_outbox_pending ON outbox(outbox_seq) WHERE status='pending'`: `['SCAN outbox USING INDEX idx_outbox_pending']` (`uses_partial_index=True`).
