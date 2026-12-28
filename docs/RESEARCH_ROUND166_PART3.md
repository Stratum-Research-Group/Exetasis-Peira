# Research Round 166 Part 3 — Integrated Worker + Outbox Crash Matrix (`#4`)

**Review commit addressed:** `999df68` (Critical item #4 — integrated worker + outbox recovery)
**Base commit:** `5b4257cfa92a11d96f6168609b13c3f56b93579d`
**Worker:** `round166_worker.py` (unchanged)

## Results — `research_round166_part3.py` (`runs_v3/research_round166_part3/results.json`)
Tested **5 crash boundaries × 2 sequential same-fact ops (`Z` rev 1 → `0.30`, then `A` rev 2 → `0.60`) = 10 real `os._exit(73)` crash-recovery scenarios**, each followed by two fresh-process retries with zero inherited state:

| Boundary | Status | Journal Versions | Replayed Revs | `(mem, idx, replay)` | Pending Left |
| --- | :---: | --- | --- | --- | ---: |
| `before_ckpt_replace` | PASS | `[1, 2]` | `[2, 0, 0, 0]` | `(0.6, 0.6, 0.6)` | `0` |
| `before_ckpt_meta` | PASS | `[1, 2]` | `[2, 0, 0, 0]` | `(0.6, 0.6, 0.6)` | `0` |
| `after_stage_saved` | PASS | `[1, 2]` | `[2, 0, 0, 0]` | `(0.6, 0.6, 0.6)` | `0` |
| `after_idx_save` | PASS | `[1, 2]` | `[2, 0, 0, 0]` | `(0.6, 0.6, 0.6)` | `0` |
| `after_journal` | PASS | `[1, 2]` | `[2, 0, 0, 0]` | `(0.6, 0.6, 0.6)` | `0` |
