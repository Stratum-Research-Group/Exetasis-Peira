# Research Round 170 — Pre-Export Source Validation, Permission-Filtered Exact Reranking & Interrupted Export Recovery

**Review commit addressed:** `15f1260` (Round 169 review)
**Base commit:** `4c38848aa0ddbfdba89f0e267e7ab5933a687a5a`
**Worker:** `round170_worker.py` (extends `round169_worker.py`)
**Keep autonomous permanent writes in shadow mode.**

## Changes in `round170_worker.py`
1. **Validate source snapshot before export (`#1`, `15f1260`):**
   - `export_journal_to_outbox_v170` reads the entire `publications` journal inside one SQLite `BEGIN` snapshot and validates contiguous `[1..N]`, SQL/JSON column equality, exact finite 1D `committed_value`, `value_sha256`, `prev_event_hash` chain, `expected_session_id`, `expected_terminal_ver`, and `expected_terminal_eh` **before writing a single row to destination outbox**.
2. **Permission-filtered bounded exact reranking (`#2`, `15f1260`):**
   - `rerank_eligible_only_v170` restricts **both** seed selection and candidate expansion strictly to `elig_ids`, returns empty array when `elig_ids.size == 0`, clamps `k` and `seed_k` to `elig_ids.size`, and asserts zero unauthorized IDs before returning.

## Results — `research_round170.py` (`runs_v3/research_round170/results.json`)
- **#1 Source validation before export (`5/5`):** intact export passed; `tampered_value`, `broken_chain`, `truncated_source`, `wrong_session` all failed closed with `(0, 0)` rows written to destination.
- **#2 Permission-filtered rerank (`8/8`):** mask sizes `0, 1, 9, 10, 15, 16, 32` plus `20/20` random sparse masks (with strictly higher true scores on excluded rows) returned `0` unauthorized IDs and `100%` exact ordered agreement with the filtered FP32 reference.
- **#3 Interrupted export recovery + concurrent race:** `rc=73` after enqueueing 1 of 2 events; 2 concurrent exporters converged to `[0.3, 0.6]`, `pending_left=0`, double retry `{'enqueued': 0, 'skipped_existing': 2, 'drained': 0}`.

### Unit Tests
- `tests/` discovery: **47/47 OK** (`5.905s`).
