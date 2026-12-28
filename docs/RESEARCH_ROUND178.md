# Research Round 178 — Versioned Channel Membership, Reliable Migration Failure Detection, and Real 3-Arm Executable Router

**Review baseline:** `f350dcf` (`f350dcf920200e66fc99d33fc15045500f8e08f8`)  
**Parent repo commit:** `fafa2320acf26c60fd81a781a17c9991b8c0650c`  
**Unit tests:** `60/60 OK` (`test_manifold_v1`, `test_manifold_v2`)

## Summary of Fixes & Results

### 1. Versioned Channel Membership (`#1`, `research_round178.py`)
`AuthBoundCompactCacheV178.query_dual_channel_versioned` carries a strict `membership_ver` and validates `expected_membership_ver` and `expected_gen`:
- Paused reader holding `mv=1` resumed after migration to `mv=2`: strictly refused with **`membership_ver_mismatch`** and zero returned IDs.
- Retry with current `mv=2`: succeeded with fact `2` moved to dormant channel.

### 2. Reliable Migration Failure Detection (`#2`, `research_round178.py`)
Strict independent validator checks exact `got_gen == exp_gen`, `got_mv == exp_mv`, and `served > 0` across `1,600` concurrent calls:
- Clean run: `served=1,600`, `gen_mismatches=0`, `mv_mismatches=0`, `passed=True`.
- Forced `+1,000` generation control: **`gen_mismatches=1,600`**, `passed=False`.
- Forced `100%` refusal control: **`served=0`**, `availability_ok=False`, `passed=False`.

### 3. Real Executable 3-Arm Adaptive Router (`#7`, `research_round178_part2.py`)
Timed `_dispatch_routed_v178` directly as a randomized third arm alongside `always_fp32` and `always_avx512` (`40` sessions/density on fresh `Q[400:560]`, **`912/912` exact ordered checks**):
| Density | `always_fp32` | `always_avx512` | `routed_actual` | Regret vs Best Fixed | Beats Both | `p99_routed` |
| ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `0.10` | 61.93 ms | 70.56 ms | **52.78 ms** | **-9.15 ms** | **`True`** | 2.376 ms |
| `0.25` | 203.67 ms | **160.96 ms** | 175.05 ms | **+14.10 ms** | **`False`** | 7.945 ms |

Real third-arm timing exposes that the `L <= 2` cutoff beats both fixed methods at `10%` eligibility (`-9.15 ms`) but incurs `+14.10 ms` regret at `25%` eligibility, where the larger compact FP32 rebuild needs a higher reuse threshold. Keep `fixed avx512` as fallback when density is higher or unknown.

## Artifact Checksums
- `runs_v3/research_round178/results.json`: `c900ef6c3cccb9ae53b347e79eb40e8991d49da4cc40fc1e19f8020151c68f63`
- `runs_v3/research_round178_part2/results.json`: `71ba89c80954dae6246de49a7a2d45570656740b3e3c00817a432879eb393018`
- `runs_v3/research_round178_part3/results.json`: `6f38b43ee09e237453d42c50226c4d1167f85a74bcf7ba915bb1da5aad64f8cc`
- `runs_v3/research_round178_part4/results.json`: `7c6bfa27693fce54331dd1ac1ed93a06f278633b1e545de57963131b28e1500a`

### 4. Sample Audit & Fixed 57,638 vs 100,000-Doc Comparison (`#4`, `#5`, `#6`, `research_round178_part3.py`)
- **Exact audit:** `r177_vs_r176 = 323`, `r177_vs_r173_r175 = 0`, `unused_after_r173_r176_excl = 824`.
- **Corpus-size isolation (preserving exact FiQA memberships by global doc ID):**
| Corpus Size | `8+2` Dor Hit@10 | `8+2` nDCG@10 | `7+3` Dor Hit@10 | `7+3` nDCG@10 | Paired `diff` (95% CI) |
| ---: | ---: | ---: | ---: | ---: | --- |
| `57,638` | 275/628 (0.4379) | 0.3076 | 310/628 (0.4936) | 0.3105 | `+0.00287` (`[+0.00048, +0.00538]`) |
| `100,000` | 274/628 (0.4363) | 0.3055 | 307/628 (0.4889) | 0.3086 | `+0.00309` (`[+0.00074, +0.00548]`) |

### 5. 1,000-Session Service Tail-Latency Validation (`#8`, `research_round178_part4.py`)
| Density (`n=1,000`) | Method | Total (ms) | p50 (ms) | p95 (ms) | p99 (ms) |
| ---: | --- | ---: | ---: | ---: | ---: |
| `0.10` | `always_fp32` | 2,032.12 | 1.902 | 2.838 | 4.512 |
| `0.10` | `always_avx512` | 1,845.44 | 1.652 | 3.839 | 4.835 |
| `0.10` | `density_aware_routed` | **1,650.65** | 1.697 | **2.720** | **3.992** |
| `0.25` | `always_fp32` | 4,730.23 | 4.595 | 6.262 | 7.516 |
| `0.25` | `always_avx512` | **3,038.02** | **2.765** | **6.255** | **7.473** |
| `0.25` | `density_aware_routed` | 3,129.28 | 2.833 | 6.391 | 7.474 |

## Open Items
- Round 178 `#3` (full live 2,294-response API sweep of both policies) and `#4` (independent adoption dataset outside FiQA) remain open for follow-up.
- Keep autonomous permanent writes and shared production serving in shadow mode pending independent review of Round 178.
