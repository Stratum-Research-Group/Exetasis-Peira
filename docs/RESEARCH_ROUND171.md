# Research Round 171 — Mandatory Export Binding, Pre-Write Transition Simulation, Strict Binary Mask Validation & Optimized FP32 Same-Host Comparison

**Review commit addressed:** `ac13426` (Round 170 interim review)
**Base commit:** `816ae13a6a7da921fca93bdbdb56998e06744172`
**Worker:** `round171_worker.py` (extends `round170_worker.py`)
**Keep autonomous permanent writes in shadow mode.**

## Changes in `round171_worker.py`
1. **Mandatory terminal binding & pre-write transition simulation (`#1`, `ac13426`):**
   - `export_journal_to_outbox_v171` requires `(expected_session_id, expected_terminal_ver, expected_terminal_eh)` by default (`require_terminal_binding=True`).
   - Checks every SQL `vid == rec['next_rev']` and simulates all revision transitions (`rev == sim_revs[fid] + 1`) and `fid` bounds against destination `outbox_meta` **before writing a single row**.
2. **Strict binary eligibility mask validation (`#2`, `ac13426`):**
   - `_validate_binary_mask_v171` validates 1D shape, exact length `N`, and `bool` or `{0, 1}` integer dtype **before** Boolean coercion (rejects `NaN`, `-1`, `2`, floats, 2D, and wrong-length masks).

## Results

### Part 1 — `research_round171.py` (`runs_v3/research_round171/results.json`)
- **Export integrity (`3/3`):** `default_unbound_refused=True`, `invalid_second_vid_zero_dest_mutation=True` (`(0, 0)` rows in destination), `intact_bound_export=True`.
- **Malformed masks (`7/7`):** `nan_mask`, `neg_one_mask`, `value_two_mask`, `float_mask`, `2d_mask`, `wrong_len_mask` all rejected; `valid_binary_int_mask` passed.

### Part 2 — Same-Host Optimized FP32 vs Fused AVX2 / AVX-512F (`runs_v3/research_round171_part2/results.json`)
Reuses a pre-compacted FP32 matrix with `argpartition` + deterministic tie sort (charging compaction separately as `setup_ms`), `50,000 × 384` real cached MiniLM, `300` randomized 3-way queries per regime:

| Regime | Eligible Docs | FP32 Setup (ms) | Opt FP32 p50/p99 (ms) | AVX2 p50/p99 (ms) | **AVX-512F p50/p99 (ms)** | Exact Top-10 |
| --- | ---: | ---: | ---: | ---: | ---: | :---: |
| `elig_100pct` | `50,000` | `0.000` | `3.328 / 3.954` | `1.762 / 2.378` | **`1.450 / 2.122`** | `300/300` |
| `elig_50pct` | `24,832` | `8.024` | `1.679 / 2.135` | `1.891 / 2.368` | **`1.683 / 2.160`** | `300/300` |
| `elig_10pct` | `5,065` | `6.347` | **`0.109 / 0.257`** | `0.272 / 0.444` | `0.221 / 0.374` | `300/300` |

- At **100% eligibility**, fused `AVX-512F INT8` is **`2.30×` faster median** (`1.86×` faster p99) than optimized FP32.
- At **50% eligibility**, per-query latency ties (`1.683` vs `1.679 ms`), and fused `AVX-512F` avoids the **`8.024 ms`** compaction rebuild on permission churn.
- At **10% eligibility**, compact `FP32` wins once the mask is reused across **`> 56` queries** (amortizing `6.347 ms` setup); fused `AVX-512F` wins on dynamic per-query masks.

### Unit Tests
- `tests/` discovery: **47/47 OK** (`5.764s`).
