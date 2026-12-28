# Research Round 172 — Strict Integer Validation, Atomic Destination Conflict Check, Read-Only Inspector, Exact Boundary Ties & Experimental Mask-Lifetime Crossover

**Review commit addressed:** `8a2a066` (Round 171 review)
**Base commit:** `781a2e31722dc31c3d17e0d09836839cc78a88eb`
**Worker:** `round172_worker.py` (extends `round171_worker.py`)
**Keep autonomous permanent writes in shadow mode.**

## Changes in `round172_worker.py`
1. **Strict integer validation (`#1`, `8a2a066`):** `_require_strict_int` rejects `bool`, `float` (including `2.5`), numeric strings, and missing fields on all SQL & JSON IDs, versions, and revisions.
2. **Atomic destination conflict pre-check (`#2`, `8a2a066`):** `export_journal_to_outbox_v172` validates all incoming events against existing destination `outbox` rows inside one `BEGIN IMMEDIATE` transaction **before** mutating `kv_state`, `outbox`, or `mixed_events`.
3. **Separate read-only inspection (`#3`, `8a2a066`):** removed the `require_terminal_binding=False` publication bypass; added strictly read-only `inspect_journal_prefix_v172`.
4. **Exact deterministic boundary-tie top-k (`#7`, `8a2a066`):** `opt_fp32_topk_exact_ties_v172` retains all indices with `sc >= thr` before applying `np.lexsort((global_id, -score))[:ok]`.

## Results

### Part 1 — `research_round172.py` (`runs_v3/research_round172/results.json`)
- `readonly_inspector`: **PASS**
- `fractional_sql_vid_2_5_rejected`: **PASS** (`(0, 0, 0)` destination writes)
- `existing_dest_op2_conflict_atomic`: **PASS** (destination stayed `(1, 1, 1)`)
- `intact_bound_export`: **PASS**
- `exact_17row_boundary_tie`: **PASS** (`[16, 0, 1, 2, 3, 4, 5, 6, 7, 8]`)

### Part 2 — Experimental 10% Mask-Lifetime Session Crossover (`runs_v3/research_round172_part2/results.json`)
`50,000 × 384` real cached MiniLM (`elig=4,962/50,000`, `5` randomized paired session reps per lifetime):

| Mask Lifetime `Q` | Compact FP32 Session (ms) | Fused AVX-512F Session (ms) | Winner |
| ---: | ---: | ---: | :---: |
| `1` | `2.263` | **`0.978`** | **`avx512`** |
| `16` | **`2.777`** | `5.169` | **`compact_fp32`** |
| `32` | **`4.131`** | `8.284` | **`compact_fp32`** |
| `56` | **`6.523`** | `13.575` | **`compact_fp32`** |
| `57` | **`6.615`** | `15.352` | **`compact_fp32`** |
| `64` | **`8.200`** | `18.988` | **`compact_fp32`** |
| `128` | **`14.289`** | `34.141` | **`compact_fp32`** |
| `256` | **`26.371`** | `61.453` | **`compact_fp32`** |

Measuring complete warm sessions shows `compact_fp32` crosses over well before `Q=57` (between `Q=1` and `Q=16`) when permissions stay static, while fused `AVX-512F` wins by `2.31×` at `Q=1` (dynamic per-query permissions).

### Unit Tests
- `tests/` discovery: **47/47 OK** (`3.945s`).
