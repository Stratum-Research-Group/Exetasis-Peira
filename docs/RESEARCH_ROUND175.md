# Research Round 175 — Mandatory Authority Freshness, Revision Reconciliation, 10k Concurrent Cache, Live 7+3, and Sample Separation

**Review baseline:** `e5e8ca1` (`e5e8ca129b7ff0b4f6764b52ab02aa8772a19e85`)  
**Parent repo commit:** `2cf258597b5fdf774b1fa899239e83d0c439373a`  
**Unit tests:** `60/60 OK` (`test_manifold_v1`, `test_manifold_v2`)

## Summary of Fixes & Results

### 1. Mandatory Authority Freshness (`#1`, `research_round175.py`)
`AuthBoundCompactCacheV175` requires caller-supplied `expected_store_id` and strict non-negative integer `min_auth_rev` on every live read:
- Missing `min_auth_rev`: refused with `missing_required_min_auth_rev` (zero IDs).
- Missing `expected_store_id`: refused with `missing_expected_store_id` (zero IDs).
- Same-store backup paired with unchanged checkpoint and live floor: refused with `stale_auth_rev` (zero IDs).

### 2. Revision Metadata Reconciliation (`#2`, `research_round175.py`)
Cross-checks committed `proposals` (`status='committed'`) against durable `publications` in `pub_p` on **every** read (both warm and cold paths):
- `tamper_2_to_17`: refused identically on warm & cold paths with `proposal_publication_rev_mismatch` (zero IDs).
- `missing_proposal`: refused identically on warm & cold paths.
- `wrong_fact`: refused identically on warm & cold paths.

### 3. 10,000 Concurrent Overlapping Calls (`#3`, `research_round175.py`)
Thread-safe `AuthBoundCompactCacheV175` (`threading.RLock`, `max_entries=16`) across `8` workers, `2` stores, `2` sessions, and periodic revocations:
- `total_calls=10,000`, `hits=9,972`, `rebuilds=28`, `evictions=12`, `mixed_tuples=0`, `exceptions=0`.

### 4. Live `7+3` Serving & Independent Baseline Fault Controls (`#4` & `#5`, `research_round175_part2.py`)
- Actual `7+3` retrieval through `AuthBoundCompactCacheV175` returned `10` unique authorized IDs.
- Revocation enforced in both active and dormant channels (`0` and `10` excluded).
- Forced fault controls caught: `wrong_first=True`, `revoked_dormant=True`, `dropped=True`.

### 5. Sample Separation Audit & Marginal Dormant Slot Value (`#6` & `#8`, `research_round175_part2.py`)
- **Overlap audit:** `|R173 ∩ R174| = 447`.
- **Fresh R175 set:** `1,600` deduplicated FiQA `train` queries strictly disjoint from test, dev, R173, and R174 (`r175_overlap = 0`, `n_act=442`, `n_dor=812`).
- **Marginal dormant slot contributions:** `[slot 1: +271, slot 2: +80, slot 3: +52]`.

| Policy (`total_k=10`) | Active ID Loss | Exact 95% UB | Dormant Hit@10 | Overall nDCG@10 |
| --- | ---: | ---: | ---: | ---: |
| `active_only_10_0` | 0/442 | 0.00675 | 0/812 (0.0000) | 0.2818 |
| `dual_9_1` | 0/442 | 0.00675 | 271/812 (0.3337) | 0.3082 |
| `dual_8_2` | 0/442 | 0.00675 | 351/812 (0.4323) | 0.3171 |
| `dual_7_3` | 0/442 | 0.00675 | 403/812 (0.4963) | 0.3215 |

## Artifact Checksums
- `runs_v3/research_round175/results.json`: `87d330ec434a038a0cd49c01c4e307e5f540161afad17cc7fa35f1184fde0cbd`
- `runs_v3/research_round175_part2/results.json`: `d6590ae1e2ea1810906ef5592ee6cc39338205937397336b86e1e9354894c910`
- `runs_v3/research_round175_part3/results.json`: `26dd79d75c31b0a5ecae893d60c3a4a978d39c1277e5ab9964d35910c6d7998b`

### 6. Capped 128 MiB Routing with Per-Query Parity (`#7`, `research_round175_part3.py`)
Ran inside `systemd-run --user --scope -p MemoryMax=128M -p MemorySwapMax=0` across `L=4..8` (`5` randomized paired reps each, `10%` eligibility, raw mmap slices):
- **`exact_ordered_checks = 300/300`** against full eligible lexicographic FP32 sorting (verified outside the timer for every timed call).
- **`forced_mismatch_control_caught = True`**, `majflt_delta = 0`.
- Paired medians & `(fp32 - avx512)` ranges:
  - `L=4`: `fp32=1.355 ms`, `avx512=1.661 ms`, diff `[-3.660, -0.089]` → `compact_fp32`
  - `L=5`: `fp32=1.406 ms`, `avx512=1.956 ms`, diff `[-1.465, -0.323]` → `compact_fp32`
  - `L=6`: `fp32=1.546 ms`, `avx512=2.195 ms`, diff `[-0.865, +0.910]` → `compact_fp32`
  - `L=7`: `fp32=1.610 ms`, `avx512=2.355 ms`, diff `[-0.876, +0.005]` → `compact_fp32`
  - `L=8`: `fp32=1.723 ms`, `avx512=2.930 ms`, diff `[-1.428, -0.311]` → `compact_fp32`

## Open Items
- All eight Round 175 investigations have committed results and verified manifests.
- Keep autonomous permanent writes and shared cache serving in shadow mode pending independent review of Round 175.
