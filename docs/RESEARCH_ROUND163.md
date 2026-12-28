# Research Round 163 — 100,000-Operation Hash-Chained Mixed-Event Replay Soak

**Review commit addressed:** `a3c606c` (#2 — 100k mixed-history replay milestone)
**Base commit:** `d14d68b5ace364d6143c3266675b7cf426b77fce`
**Keep autonomous permanent writes in shadow mode.**

## Results — `research_round163.py` (`runs_v3/research_round163/results.json`)
- **Scale:** `100,000` hash-chained mixed events (`accept`, `reject`, `idempotent_replay`, `revoke`, `reinstate`) in SQLite WAL (`mixed_events`).
- **Write time:** `1122.2 ms` (`27.10 MB` DB on disk after `wal_checkpoint(TRUNCATE)`).
- **Independent replay time:** `846.5 ms` (full SHA-256 chain & terminal hash verification from `initial_state + mixed_events` alone).
- **Exactness:** `max_val_diff=0.0` (exact bit-for-bit match on values, revisions, and eligibility).
- **Positive controls:**
  - Mid-stream tamper (`seq=50000` payload edit): detected (`Mixed ledger digest mismatch at seq=50000`).
  - Tail truncation (`seq=100000` deleted): detected (`Mixed ledger length 99999 != expected 100000`).
