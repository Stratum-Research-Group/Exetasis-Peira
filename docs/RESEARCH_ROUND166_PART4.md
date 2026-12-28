# Research Round 166 Part 4 — Atomic Read Freshness Under Contention (`#6`)

**Review commit addressed:** `999df68` (High item #6 — atomic read freshness with identical query projection)
**Base commit:** `66031d29beb388b3140cd61995d4637d9b0b6240`
**Worker:** `round166_worker.py` (unchanged)

## Results — `research_round166_part4.py` (`runs_v3/research_round166_part4/results.json`)
- **Setup:** `100` `Barrier(2)`-synchronized trials racing a writer committing `v2 = [0, 0, 0.30, 0.25]` against a reader after `v1 = [0, 0, 0.30, 0]` (identical `0.30` projection onto `q = [0, 0, 1, 0]`).
- **Outcome:** `seen_gen1_same_score=51`, `seen_gen2_same_score=49`, `refused=0`, `invalid=0`, `writer_errors=0` (`all_ok=True`).
