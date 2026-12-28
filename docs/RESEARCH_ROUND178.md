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

## Open Items
- Round 178 `#3` (full live 2,294-response comparison of `8+2` and `7+3`), `#4` (independent adoption dataset), `#5` (fixed 100k comparison), `#6` (third-slot decision), and `#8` (1,000-session tail-latency validation) remain open for follow-up.
- Keep autonomous permanent writes and shared production serving in shadow mode pending independent review of Round 178.
