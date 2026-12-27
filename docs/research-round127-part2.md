# Research Round 127 (Part 2) — Transaction-Boundary Matrix, Durable Worker Risk/Power, Query-345 Regression, and Full-Generation Reader Parity

Completes remaining Round 127 items (**#3, #4, #5, #7**) from review commit `31fbbe3e7a6d5211d15f046d879fe9f8629c1526` against parent `dddc3bf16782fa67b7934eae820434ca56239c81`.

## Summary

- **Script:** `research_round127_part2.py` (`OPENBLAS_NUM_THREADS=2`, `12.25s`, `script_sha256`: `a2b8d69a00efae5ceab45d0d7a32691060a3121de8579433655b069c0bab6b51`).
- **Artifact:** `runs_v3/research_round127_part2/results.json` (`SHA-256: eecfa7dd752ed68157b1c68c18f21f8d718d0e29d9fcf1eb70849b84ec32a3fe`, `MANIFEST.sha256`: `results.json: OK`).

## #3 · Critical · Transaction-boundary process exits with competing writer & double recovery

Forced `os._exit(73)` on `f0:v1`, followed by competing writer `f0:v2` and **two** recoveries of `f0:v1`, compared against serial reference:

| Crash hook | `crash_rc` | `index_equal` | `memory_equal` | `journal_equal` | `ledger_spent_equal` | `version` | `pending_after` | Result |
|---|---:|---|---|---|---|---:|---:|---|
| `post_mem_replace` | `73` | `True` | `True` | `True` | `True` | `2` | `0` | **`True`** |
| `post_idx_replace` | `73` | `True` | `True` | `True` | `True` | `2` | `0` | **`True`** |

## #4 · Critical · Durable worker-level risk & power (`400` sessions × `5` steps each)

Each session uses an isolated `RiskBudgetLedger` (`total_budget = 0.05`) + `DecisionStore` + `canonical_request_hash` + `verify_probe_only_interval_bound(..., return_state=True)` (`ρ_true = 0.25`):

- **Null (`signal_scale = 0.0`):** **`0 / 400`** accepted sessions (`rate = 0.0000`, `one_sided_95_upper = 0.0067 <= 0.05`, `defers = 0`).
- **Useful alternative (`signal_scale = 0.8`):** **`399 / 400`** accepted sessions (`power = 0.9975`, `defers = 4`).
- `ok`: **`True`**

*Scope note:* Full 10,000-session durable worker sweeps with drift and rank transitions remain open for future scale testing.

## #5 · High · Query-345 regression test & 3 fresh held-out 100k seeds

- **Named regression (`seed = 126701, query_idx = 345`):** `gap_top1_top16 = 0.03127407`, `expanded = True`, `fixed16_hit = False`, `fixed32_hit = True`, **`adapt_hit = True`**.
- **3 fresh held-out seeds (`127700, 127701, 127702`, `N = 100,000, d = 384`, `750` total queries, frozen `gap < 0.05`):**
  - `@16`: **`750 / 750`** (`rerank_p95_ms = 0.0114`)
  - `@32`: **`750 / 750`** (`rerank_p95_ms = 0.0127`)
  - `adapt16 → 32`: **`750 / 750`** (`expanded = 609`, `mean_candidates = 28.992`, `rerank_p95_ms = 0.0079`)

## #7 · High · Continuous readers & complete restart durable-state parity (`102` writes)

Uninterrupted vs interrupted (`os._exit(73)` post-`mem.json` on `f0:v1`, then `f0:v2` and `w2..w101`), asserting **exact score matrix** on every reader snapshot:

- `index_equal`: **`True`**
- `memory_equal`: **`True`**
- `journal_equal`: **`True`**
- `version_equal`: **`True`** (`102`)
- `ledger_spent_equal`: **`True`** (`0.04951456310679612`)
- `pending_after`: **`0`**
- `reader_counts`: **`1,595 / 1,755`**
- `distinct_generations`: **`103 / 103`** (every version `0..102` observed!)
- `reader_errors`: **`0 / 0`**
- `ok`: **`True`**
