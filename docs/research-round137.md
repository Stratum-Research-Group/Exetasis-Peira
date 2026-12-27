# Research Round 137 — Quarantine Migration, Exact FP64 Restoration, Boundary Replay & Bounded Adaptive Shortlist

Addressing review **`0a246b3`** (parent commit **`c7c521d70bfb246c370450c914f295b4396238db`**).

## Artifacts & Verification
- **Worker:** `round137_worker.py` (SHA-256: `e1115e56ca09668788c46a8d8ec03916dd3cac166212966d05abbefc94b2e0da`)
- **Script:** `research_round137.py` (SHA-256: `8d54900bc5d8ca7f0c084945637eab7435eb568223b5caeba78ebc480529a3b0`)
- **Results:** `runs_v3/research_round137/results.json` (SHA-256: `fcc64a2d50f4e7ee04ecf159a6aca62442bb55aff2477e3a3f6c28151dedf7d1`)
- **Manifest check:** `sha256sum -c MANIFEST.sha256` -> `results.json: OK`
- **Elapsed:** `18.61 s` (`OPENBLAS_NUM_THREADS=2`, Linux)

## Results Summary

### #1 (Critical) — Migration of Previously Quarantined Round 135 Records
`round137_worker.py` scans both `status = 'pending_apply'` and previously quarantined `status = 'invalid_quarantined'` rows during recovery and migrates them to `'invalid_quarantined_repaired'` while restoring authoritative memory and index state (`134 → 135 → 137`).

| Case | Final Status | Memory | Index | OK |
| --- | --- | ---: | ---: | --- |
| `r135_quarantined_neg` | `invalid_quarantined_repaired` | `0.3` | `0.30000001192092896` | `true` |
| `r135_quarantined_empty` | `invalid_quarantined_repaired` | `0.3` | `0.30000001192092896` | `true` |

### #2 (Critical) — Exact FP64 Committed-Memory Restoration
Committed recovery restores exact FP64 `target_json` from `proposals` (falling back to the FP32 checkpoint only when no committed FP64 row exists), preserving sub-`1e-6` updates (`0.30 + 5e-7`).

- Expected FP64: `0.3000005`
- Restored FP64: `0.3000005` (`ok: true`)

### #3 (Critical) — Idempotent Replay at Numerical Boundaries (`±2e38`)
Retry validation runs before fresh FP32 target arithmetic so valid large commits (`±2e38`) replay idempotently without FP32 overflow, while fresh overflow (`2e38 + 2e38`) still raises `ValueError` with zero spend.

| Case | First Call | Retry Replayed | Fresh Overflow Raised | OK |
| --- | --- | --- | --- | --- |
| `sign_+1` | `accept` | `true` | `true` | `true` |
| `sign_-1` | `accept` | `true` | `true` | `true` |

### #5 (High) — Mathematically Bounded Adaptive Shortlist Retrieval
Using the exact unit-query residual-norm bound
\[
|q^\top(x - \hat{x})| \le \|x - \hat{x}\|_2
\]
across three `100,000 × 384` workloads (`1,000` queries each):

| Workload | Fixed Top-16 Misses | Fixed Top-64 Misses | Bound-Adaptive Misses | Mean Candidates Checked | OK |
| --- | ---: | ---: | ---: | ---: | --- |
| `original` | `0` | `0` | `0` | `70569.559` | `true` |
| `similar_0.010` | `81` | `0` | `0` | `100.0` | `true` |
| `near_dup_0.003` | `436` | `39` | `0` | `100.0` | `true` |

The exact residual-norm bound achieved **`0/1,000` misses** on every workload, including `near_dup_0.003` where fixed top-16 missed `436` and fixed top-64 missed `39`. On clustered workloads (`similar_0.010`, `near_dup_0.003`), mean candidates checked remained `100.0` (0.1% of the 100k pool); on the isotropic `original` workload the loose worst-case `l2` bound expanded to `70569.559` mean candidates, highlighting a clear next optimization opportunity (tighter per-query or subspace error bounds for isotropic distributions).

## Open Items (Round 137 Part 2)
- `#4` (High): 10,000 randomized interrupted sessions with preselected random crash positions and independent serial reconciliation.
- `#6` (High): Physical storage locality (`k = 1,000`) and reduced readahead on `btrfs`.
