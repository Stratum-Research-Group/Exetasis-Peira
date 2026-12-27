# Research Round 142 — Retrieval Exclusion of Unresolved Knowledge, Atomic Eligibility & Integrated Fused Bounded Search

Addressing review **`230d49c`** Critical items `#1`, `#2`, and High item `#5` (parent commit **`1253738d2a4652c628154f5265e20c08798db081`**).

## Artifacts & Verification
- **Worker:** `round142_worker.py` (SHA-256: `3f6aa040724194b7cfd973be70346366e43ffca9673b1fb81723abdaf4ae05de`)
- **Script:** `research_round142.py` (SHA-256: `add4197e017bf561adbdd08231fff86cda67b674ccadf27ed7c61ebf6490ab12`)
- **Results:** `runs_v3/research_round142/results.json` (SHA-256: `15ebd749ae141e3484c1a38558e48b938d3ab8e90cd8bcc483fb9b5baed4428d`)
- **Manifest check:** `sha256sum -c MANIFEST.sha256` -> `results.json: OK`
- **Overall:** `all_ok: true` (script exits non-zero on any failure) — `3.53 s` (`OPENBLAS_NUM_THREADS=2`, Linux, `gcc -O3 -march=native`)

## Results Summary

### #1 (Critical) — Exclude Unresolved Knowledge from Retrieval
`round142_worker.py` adds a durable `row_eligibility` table (`(session_id, fact_id) PRIMARY KEY, eligible, status, reason`) plus `retrieve_eligible_top_k` and `get_row_eligibility`. Across all four legacy origin cases where raw scoring still ranked corrupted `fact 0` highest:

| Origin | Raw Top-1 | `fact 0` Eligibility | `retrieve_eligible_top_k` Top-1 | OK |
| ---: | --- | --- | --- | --- |
| `0.000` | `fact 0` | `eligible=false` (`unresolved_corrupt`) | **`fact 1` (`0.30000001192092896`)** | `true` |
| `+0.125` | `fact 0` | `eligible=false` (`unresolved_corrupt`) | **`fact 1` (`0.30000001192092896`)** | `true` |
| `-0.125` | `fact 0` | `eligible=false` (`unresolved_corrupt`) | **`fact 1` (`0.30000001192092896`)** | `true` |
| `+0.100` | `fact 0` | `eligible=false` (`unresolved_corrupt`) | **`fact 1` (`0.30000001192092896`)** | `true` |

### #2 (Critical) — Atomic Publication of Knowledge Eligibility
`mark_unresolved_atomic` updates `proposals.status = 'unresolved_corrupt'` **and** sets `row_eligibility.eligible = 0` inside one SQLite transaction.

- Genuine `os.fork()` + `os._exit(73)` exits at `after_mark_unresolved`: **`20 / 20` passed, `20 / 20` exit code `73`** (`ok: true`).
- Immediately after each crash exit (before retry), `proposals.status == 'unresolved_corrupt'`, `row_eligibility.eligible == False`, and `retrieve_eligible_top_k` already excludes `fact 0` and returns valid `fact 1`.

### #5 (High) — Integrated Fused C INT4 + Higham Bounds + Exact FP64 Reranking (`100k × 384`, `50` Queries)
- **Exact winner agreement:** **`50 / 50`** (`ok: true`)
- **Mean candidates reranked:** **`4,579.48`**
- **`direct_fp32` `p95`:** `7.07 ms`
- **`fused_c_int4` scan only `p95`:** `12.78 ms`
- **`fused_c_int4` + bounds + exact FP64 rerank `p95`:** **`18.89 ms`**

## Open Items (Future Round)
- `#3` (High): Verified reconstruction of ambiguous origins from external backup/audit logs.
- `#4` (High): Durable evidence and replacement provenance columns on `proposals`.
- `#6` (High): Enforced cgroup/rlimit equal-physical-memory benchmarking across synthetic and real corpora.
