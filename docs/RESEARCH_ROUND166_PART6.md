# Research Round 166 Part 6 — 10,000-Op Chronological Outbox Soak (`#5`)

**Review commit addressed:** `999df68` (High item #5 — integrated chronological outbox soak)
**Base commit:** `616710bc94323f2914a2d26dc3ab4729d7779582`
**Worker:** `round166_worker.py` (unchanged)

## Results — `research_round166_part6.py` (`runs_v3/research_round166_part6/results.json`)
- **Operations:** `10,000` across `10` `os.fork()` restarts (`32` facts, `d=4`).
- **Write + drain time:** `2983.5 ms`; **strict `v166` replay time:** `144.5 ms`.
- **Storage / memory:** `db_mb=4.96 MB`, `peak_rss_mb=1079.0 MB` (inherits parent Python/PyTorch/NumPy imports via `round166_worker.py`).
- **Controls:** `identical_retries_noop=200`, `conflicting_duplicates_caught=100`, `pending_left=0`, `max_val_diff=0.0`.
