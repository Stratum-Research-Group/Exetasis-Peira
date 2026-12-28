# Research Round 162 — Mixed-History Replay at 1,000 (Real Worker) & 10,000 (Chained Ledger) Operations

**Review commit addressed:** `a3c606c` (#2 — mixed-history reconstruction)
**Base commit:** `4ba306ca1f75ae00107b74fe62d8701db435ad48`
**Worker:** `round161_worker.py` (unchanged)
**Keep autonomous permanent writes in shadow mode.**

## Results — `research_round162.py` (`runs_v3/research_round162/results.json`)
- **1,000-op real persisted mixed-event replay across 10 `os.fork()` restarts:**
  - `accept=800`, `reject=50`, `idempotent_replay=50`, `revoke=50`, `reinstate=50`, `unexpected_exceptions=0`.
  - All 10 restart checkpoints rebuilt `(values, revisions, eligibility)` purely from the durable hash-chained `mixed_events` ledger without reading live memory/index (`val_match=True`, `elig_match=True` on all 10 checkpoints).
  - Dual-damage positive control (`+0.5` injected into **both** live memory and live index): detected.
- **10,000-op chained mixed-event replay scale test:**
  - `ok=True`, `n_ops=10000`, `replay_ms=85.76 ms`, `max_val_diff=0.0` (exact bit-for-bit replay with full SHA-256 chain & terminal hash verification).
