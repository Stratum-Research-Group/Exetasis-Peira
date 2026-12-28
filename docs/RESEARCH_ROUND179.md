# Research Round 179 — Authoritative Versioned Membership, I/A/R Validator, and Complete `k_D = 0..10` Allocation Curve

**Parent repo commit:** `e4c01e6088358cd2bcf498372cd4237c5dc01b6f`  
**Unit tests:** `60/60 OK` (`test_manifold_v1`, `test_manifold_v2`)

## Summary of Fixes & Results

### 1. Authoritative Versioned Channel Membership (`#1`, `research_round179.py`)
`publish_membership_snapshot_v179` persists immutable, disjoint `(store_id, session_id, membership_ver) -> (active, dormant, digest)` snapshots in SQLite `channel_membership`. `AuthBoundCompactCacheV179.query_dual_channel_authoritative` rejects fractional/malformed revisions via `_require_strict_int` and validates any supplied pools against the stored authoritative digest:
- Conflicting rewrite at same `mv=2`: **blocked**.
- Overlapping active/dormant pools: **blocked**.
- Matching authoritative call: **accepted** (`mv=2`, `10` IDs).
- Conflicting caller-supplied partition claiming `mv=2`: refused with **`membership_content_mismatch`** (zero IDs).
- Fractional `expected_membership_ver=2.5`: refused with **`invalid_expected_membership_ver`** (zero IDs).

### 2. Strict Integrity / Availability / Correct Refusal Validator (`#2`, `research_round179.py`)
`evaluate_migration_metrics_v179` separates `I = 1 - N_incorrect / N_served`, `A = N_successful / N_required`, and `R = N_correctly_refused / N_expected_refusals`:
- Clean `1,600/1,600`: `I=1.0`, `A=1.0`, `passed=True`.
- Forced refusal rates **`1%, 10%, 50%, 99%, 1599/1600 (0.0625% avail), 100%`**: **all rejected** (`availability_ok=False`, `passed=False`).
- Wrong document IDs with valid generation: **rejected** (`integrity_ok=False`).
- Swapped active/dormant assignments: **rejected** (`integrity_ok=False`).

### 3. Complete Dormant-Slot Allocation Curve (`#6`, `research_round179_part2.py`)
Evaluated `k_D in {0..10}` (`k_A + k_D = 10`) on the fixed `100,000`-doc corpus (`n_act=430`, `n_dor=271`):

| `k_A + k_D` | `H_A` | `H_A` Rate | `H_D` | `H_D` Rate | `nDCG@10` |
| ---: | ---: | ---: | ---: | ---: | ---: |
| `10+0` | 276 | 0.6419 | 0 | 0.0000 | 0.2888 |
| `9+1` | 272 | 0.6326 | 96 | 0.3542 | 0.3192 |
| `8+2` | 266 | 0.6186 | 122 | 0.4502 | 0.3271 |
| `7+3` | 259 | 0.6023 | 136 | 0.5018 | 0.3308 |
| **`6+4`** | **256** | **0.5953** | **148** | **0.5461** | **`0.3349`** |
| `5+5` | 237 | 0.5512 | 156 | 0.5756 | 0.3273 |
| `4+6` | 223 | 0.5186 | 160 | 0.5904 | 0.3226 |
| `3+7` | 210 | 0.4884 | 161 | 0.5941 | 0.3212 |
| `2+8` | 187 | 0.4349 | 164 | 0.6052 | 0.3119 |
| `1+9` | 145 | 0.3372 | 166 | 0.6125 | 0.2907 |
| `0+10` | 0 | 0.0000 | 171 | 0.6310 | 0.1666 |

**Utility frontier (`k_D*` vs `V_D / V_A`):** `0.10 -> 9+1`, `0.25 -> 8+2`, **`0.50..1.50 -> 6+4`**. Moving `7+3 -> 6+4` sacrifices only 3 active hits (`259 -> 256`) to recover `+12` dormant hits (`136 -> 148`) and reaches the global `nDCG@10` peak (`0.3349`).

## Artifact Checksums
- `runs_v3/research_round179/results.json`: `725cb982109fa9363a9d7c6473660fd92fecc991db36f45a9a64cca092947e4a`
- `runs_v3/research_round179_part2/results.json`: `df962bb40808e84430386f78fa5707e30b619a0c800a2368ba38fbb4dfee7567`
- `runs_v3/research_round179_part3/results.json`: `fd5cfaed37a6200d209477af4ff6f15b409655f3cda755298eebbd87a37e7f27`
- `runs_v3/research_round179_part4/results.json`: `86b5edc3f4bc7f7684f4f3573154ac8db5514634f97170ee3f4586250406bfe7`
- `runs_v3/research_round179_part5/results.json`: `507412ff60d2755ee2cf70da2e9953b94f19ecd15aee6013853eb6a7645f9391`
- `runs_v3/research_round179_part6/results.json`: `4646876023a6318e8ea41a200623bc5991f3c46313027716cecf93c8329d0f52`

### 4. Fair Persistent Compact FP32 Cache vs AVX-512F (`#8`, `research_round179_part4.py`)
`1,000` sessions sharing `10` permission masks (`1,000/1,000` exact parity at both densities):

| Density | Method | Rebuilds | Total (ms) | p50 (ms) | p95 (ms) | p99 (ms) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `0.10` | `rebuilt_compact_fp32` | 1,000 | 2,147.36 | 2.076 | 3.034 | 3.873 |
| `0.10` | `fixed_avx512_int8` | 0 | 2,015.33 | 1.897 | 3.776 | 5.372 |
| `0.10` | **`persistent_compact_fp32`** | **10** | **766.15** | **0.699** | **1.409** | **1.916** |
| `0.25` | `rebuilt_compact_fp32` | 1,000 | 5,398.00 | 4.941 | 8.542 | 11.390 |
| `0.25` | `fixed_avx512_int8` | 0 | 4,219.25 | 3.849 | 8.410 | 12.543 |
| `0.25` | **`persistent_compact_fp32`** | **10** | **2,255.24** | **2.056** | **4.139** | **7.080** |

Persistent compact FP32 cuts total time by **`2.63x`** vs AVX-512F at `10%` (`p99=1.916` vs `5.372 ms`) and **`1.87x`** at `25%` (`p99=7.080` vs `12.543 ms`).

### 5. Full Live 2,294-Response API Sweep (`#3`, `research_round179_part3.py`)
After memoizing checkpoint SHA-256 by `(mtime_ns, size)` and precomputing `(act_sub_X, dor_sub_X)` channel slices inside `AuthBoundCompactCacheV179`, the full `1,147 x 2 = 2,294` live comparison against the fixed `57,638`-doc FiQA corpus dropped from `>180 s` timeout to **`22 s`**:
- **`total_live_responses = 2,294`** (`8+2` and `7+3` on every query)
- **`integrity_I = 1.0`**, **`availability_A = 1.0`**, **`passed = True`**
- `cache_hits = 2,293`, `cache_rebuilds = 1`
- Latency: **`p50 = 4.967 ms`**, **`p99 = 9.882 ms`**

### 6. Independent Non-FiQA Confirmation — BEIR NFCorpus (`#4`, `research_round179_part5.py`)
`3,633` biomedical docs, `2,590` train queries (`n_act_bc = 1,043 >= 500`, `n_dor = 2,281`, deterministic 70/30 split):

| Policy | Active ID Loss | Exact 95% UB | Active Hit@10 | Dormant Hit@10 | Overall nDCG@10 | Gate |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `active_10_0` | 0/1,043 | 0.00287 | 1,713/2,511 | 0/2,281 (0.0000) | 0.2847 | `False` |
| `dual_8_2` | 0/1,043 | 0.00287 | 1,665/2,511 | 984/2,281 (0.4314) | 0.3033 | `True` |
| **`dual_7_3`** | **0/1,043** | **0.00287** | 1,622/2,511 | **1,102/2,281 (0.4831)** | **`0.3041`** | **`True`** |
| `dual_6_4` | 0/1,043 | 0.00287 | 1,589/2,511 | 1,188/2,281 (0.5208) | 0.3032 | `True` |

### 7. Density-Dependent Crossover Surface `L*(rho)` (`#7`, `research_round179_part6.py`)
| `rho` | Eligible Rows | `C_F` (ms) | `Q_F` (ms) | `Q_I` (ms) | `L*(rho)` |
| ---: | ---: | ---: | ---: | ---: | ---: |
| `0.01` | 505 | 1.949 | 0.032 | 0.166 | 14.58 |
| `0.05` | 2,523 | 4.449 | 0.079 | 0.296 | 20.52 |
| `0.10` | 5,057 | 3.272 | 0.210 | 0.693 | 6.78 |
| `0.15` | 7,446 | 3.704 | 0.413 | 1.050 | 5.82 |
| `0.20` | 10,052 | 4.450 | 0.523 | 1.249 | 6.13 |
| `0.25` | 12,438 | 5.094 | 0.679 | 1.591 | 5.58 |
| `0.50` | 24,914 | 9.064 | 1.730 | 2.250 | 17.43 |
| `1.00` | 50,000 | 18.629 | 3.705 | 1.799 | `None` (AVX-512F wins) |

## Open Items
- All Round 179 items (`#1, #2, #3, #4, #6, #7, #8`) have committed results and verified manifests.
- Keep autonomous permanent writes and shared production serving in shadow mode pending independent review of Round 179.
