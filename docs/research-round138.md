# Research Round 138 (Part 1) — Successor-Chain Integrity, Repaired-Status Audit, Exact-Score Cutoffs & FP Exclusion Bounds

Addressing review **`45621dd`** items `#1`, `#2`, `#4`, and `#5` (parent commit **`1276e749a9ac3407ef4504f713f8f54088d0b29f`**).

## Artifacts & Verification
- **Worker:** `round138_worker.py` (SHA-256: `acc2c0d775eba722ac438c5a9ace495953530db91e40de2cc81ef72b3830de5b`)
- **Script:** `research_round138.py` (SHA-256: `bb1acef7ba6fd82f24d058235528a868004b1f1f60f8a21f2400f7db8f06a86d`)
- **Results:** `runs_v3/research_round138/results.json` (SHA-256: `9da1ebdc056a25c04a467ef8cbcfd67c5eb4550cb4bc5a08e9d13b8ada3a8a63`)
- **Manifest check:** `sha256sum -c MANIFEST.sha256` -> `results.json: OK`
- **Elapsed:** `22.99 s` (`OPENBLAS_NUM_THREADS=2`, Linux)

## Results Summary

### #1 (Critical) — Historical Successor-Chain Integrity
`round138_worker.py` traces every committed successor on a fact containing an invalid legacy record (`invalid_quarantined`, `invalid_quarantined_repaired`, or malformed `pending_apply`) back to the trusted zero origin, rebasing valid historical increments (`delta = target - m_base`) in FP64 onto the trusted base and updating memory, checkpoint, and proposal rows.

| Case | After Drain | Expected | After `+0.30` | Expected Final | Unrelated `f1` | OK |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `empty_deps0` | `0.0` | `0.0` | `0.3` | `0.3` | `0.3` | `true` |
| `empty_deps1` | `0.3` | `0.3` | **`0.6`** | `0.6` | `0.3` | `true` |
| `empty_deps3` | `0.9` | `0.9` | **`1.2`** | `1.2` | `0.3` | `true` |
| `negative_deps0` | `0.0` | `0.0` | `0.3` | `0.3` | `0.3` | `true` |
| `negative_deps1` | `0.3` | `0.3` | **`0.6`** | `0.6` | `0.3` | `true` |
| `negative_deps3` | `0.9` | `0.9` | **`1.2`** | `1.2` | `0.3` | `true` |

The known two-increment contaminated fixture (`empty_deps1`) now recovers **`0.60`** (previously `0.90`).

### #2 (Critical) — Audit of Previously Repaired Records (`invalid_quarantined_repaired`)
Recovery now scans `invalid_quarantined_repaired` and `unresolved_corrupt` in addition to `pending_apply` and `invalid_quarantined`, catching residual drift left behind by Round 136 without charging extra risk budget.

| Case | After Drain | Final / Status | OK |
| --- | ---: | --- | --- |
| `r136_pos_5e7` | `0.0` | `0.3` (expected `0.3`) | `true` |
| `r136_neg_5e7` | `0.0` | `0.3` (expected `0.3`) | `true` |
| `r136_nonzero_pos_5e7` | `0.3` | `0.6` (expected `0.6`) | `true` |
| `missing_fp64_blocked` | — | `status=unresolved_corrupt`, write blocked | `true` |
| `crash_after_repair_mem_replace` | `0.0` | `spent_r1=0.0375`, `spent_r2=0.0375` | `true` |
| `crash_after_repair_status` | `0.0` | `spent_r1=0.0375`, `spent_r2=0.0375` | `true` |

### #4 (High) — Exact-Score Adaptive Retrieval Cutoffs (`100k × 384`, `1,000` Queries Each)
Scoring `seed_k` highest decoded rows against the original vectors to form `B = max_{i in S_seed} q^T x_i` and retaining rows with `h_i + r_i >= max(LB, B)` (reusing seed scores without duplicate reranking):

| Workload | LB-Only Mean | `seed_1` Mean | `seed_4` Mean | `seed_16` Mean (`p95`, `p95` ms) | `seed_64` Mean | Disagreements |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| `original` | `70,563.24` | `4,905.98` | `4,515.09` | **`4,486.21`** (`8,427`, `3.64 ms`) | `4,486.31` | **`0/1,000`** |
| `similar_0.010` | `100.00` | `100.00` | `100.00` | **`100.00`** (`100`, `1.22 ms`) | `100.00` | **`0/1,000`** |
| `near_dup_0.003` | `100.00` | `100.00` | `100.00` | **`100.00`** (`100`, `1.25 ms`) | `100.00` | **`0/1,000`** |

This reproduces the review's **`93.64%` reduction** (`70,563.24 → 4,486.21` mean unique candidates) on the `original` workload with **`0/3,000` winner disagreements**.

### #5 (High) — Floating-Point Exclusion Safety
Using outward-rounded FP32 residual `r_up = nextafter(r, +inf)` and Higham-style dot-product margin `gamma_d = (d * u) / (1 - d * u)` (`u = 2^-24`) across exact ties, near ties (`1e-6`), and rescaled queries (`1e-3, 1.0, 1e3`):

| Dimension `d` | `gamma_d` | Scales Tested | Excluded Winners | OK |
| ---: | ---: | --- | ---: | --- |
| `128` | `7.63e-06` | `1e-3, 1.0, 1e3` | **`0`** | `true` |
| `384` | `2.29e-05` | `1e-3, 1.0, 1e3` | **`0`** | `true` |
| `768` | `4.58e-05` | `1e-3, 1.0, 1e3` | **`0`** | `true` |

## Open Items (Round 138 Part 2)
- `#3` (High): 10,000 sessions incorporating genuine child-process exits (2,500 preselected exits).
- `#6` (High): Full 2×2 factorial (`random`/`learned` × `POSIX_FADV_NORMAL`/`POSIX_FADV_RANDOM`) on `btrfs` with at least 10 randomized paired cold repetitions.
