# Research Round 170 Part 2 — Live Authority Handoff (`#4`) & Randomized 10-Pair Outbox Index Benchmark (`#6`)

**Review commit addressed:** `15f1260` (Critical item #4, High item #6)
**Base commit:** `07b8440506aa09c6ae4ef0055f1d5549d6294d2c`
**Worker:** `round170_worker.py` (unchanged)

## Results — `research_round170_part2.py` (`runs_v3/research_round170_part2/results.json`)
- **#4 Live authority handoff (`150` schedules):** `stale_refused=50/50`, `omit_refused=50/50`, `current_ok=50/50`, `post_revocation_leaks=0`.
- **#6 Randomized 10-pair indexed vs unindexed drain (`2,000` rows each):** `10/10` pairs faster with `idx_outbox_pending`; `unindexed_mean_ms=147.77 ms` vs `indexed_mean_ms=70.96 ms` (**`2.08×` speedup**, paired diff range `[65.51, 90.58] ms`).
