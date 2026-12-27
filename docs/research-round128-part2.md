# Research Round 128 (Part 2) — Waiting-Writer Contention Across Commit Boundaries and Multi-Reader Stale-Correction Stress

Completes remaining Round 128 Critical items (**#2, #3**) from review commit `c1cd9e1` against parent `3716a758456be3a363aa2959fed57350ea29b1f1`.

## Summary

- **Script:** `research_round128_part2.py` (`OPENBLAS_NUM_THREADS=2`, `3.58s`, `script_sha256`: `f580fd6ba37f2d3543290758f284fefdc7bc1d7499df044ca942e860ceaff508`).
- **Artifact:** `runs_v3/research_round128_part2/results.json` (`SHA-256: 1543d09487d149dc4f2259e979916dcfa59a6b4b02d3ccc4be057033e51353f4`, `MANIFEST.sha256`: `results.json: OK`).

## #2 · Critical · Waiting second writer contending behind lock before crash + double recovery

Writer 2 (`f0:v2`) is spawned **before** writer 1 (`f0:v1`) exits `73` (sleeping `50 ms` after `os.replace` so writer 2 actively contends behind the lock), followed by **two** recoveries of writer 1:

| Crash hook | `rc1` | `rc2` | `index_equal` | `memory_equal` | `journal_equal` | `ledger_spent_equal` | `version` | `pending_after` | `ok` |
|---|---:|---:|---|---|---|---|---:|---:|---|
| `post_mem_replace` | `73` | `0` | `True` | `True` | `True` | `True` | `2` | `0` | **`True`** |
| `post_idx_replace` | `73` | `0` | `True` | `True` | `True` | `True` | `2` | `0` | **`True`** |

## #3 · Critical · 3 concurrent snapshot readers + delayed stale retries (`102` writes)

3 concurrent reader threads continuously load and score immutable checkpoints while `f0:v1`, `f0:v2`, `w2..w101`, and two delayed stale retries of `f0:v1` (at `i = 50` and after completion) execute:

- `reader_counts`: **`[620, 621, 621]`** (`1,862` total verified reads)
- `distinct_generations`: **`[103, 103, 103]`** (all 3 readers observed every version `0..102` with exact score matrices)
- `reader_errors`: **`[0, 0, 0]`**
- `wait_p99_ms`: **`23.09 ms`**
- `max_stall_ms`: **`25.03 ms`**
- `final_version`: **`102`** (`fact0_mem = 0.51`, `fact0_index = float32(0.51)`, `pending_after = 0`)
- `ok`: **`True`**

*Note:* Cross-platform Windows replay of Round 128 `#2/#3` remains open pending reviewer verification.
