# Research Round 180 — Unified Bounded Cache Lifecycle, Strict Validator, and 22,800-Output Persistent Cache Verification

**Review baseline:** `811ca04`  
**Parent repo commit:** `b4edc7b07f75fbdff9c26dda5f380c524ed621c0`  
**Unit tests:** `60/60 OK` (`test_manifold_v1`, `test_manifold_v2`)

## Summary of Fixes & Results

### 1. Unified Bounded LRU Cache Lifecycle (`#1`, `research_round180.py`)
`AuthBoundCompactCacheV180` converts `_membership_cache`, `_channel_slice_cache`, and `_ckpt_sha_cache` into bounded `OrderedDict` LRUs evicted alongside `_entries` under `max_entries`.
- After **`1,000` membership rotations** with **`max_entries=2`**:
  - `primary = 1`
  - `membership = 2` (`mem_evictions = 998`)
  - `channel_slices = 2` (`slice_evictions = 998`)
  - `ckpt_sha = 1`

### 2. Complete Response & Refusal Validation (`#2`, `research_round180.py`)
`evaluate_migration_metrics_v180` requires all 10 fields on every record, enforces empty returned IDs (`got_act == []`, `got_dor == []`) for expected refusals, and defaults `min_availability=1.0`:
- Clean `1,600/1,600`: **`passed=True`**.
- Missing `got_act`/`exp_act` fields: **rejected** (`missing_field_errors=1`).
- Expected refusal containing returned doc IDs: **rejected** (`nonempty_refusal_errors=1`).
- `1,599` successes + `1` unexpected refusal: **rejected** (`availability_ok=False`).

### 3. Persistent Compact FP32 Cache — All 22,800 Outputs Verified (`#8`, `research_round180_part2.py`)
Randomized 3-arm benchmark across `1,000` sessions × `2` densities (`10` shared masks), checking **every single query position across all 3 methods**:
- **`total_verified_outputs = 22,800 / 22,800`** (`0` mismatches).

| Density | `rebuilt_compact_fp32` | `fixed_avx512_int8` | `persistent_compact_fp32` | Speedup vs AVX-512F |
| ---: | ---: | ---: | ---: | ---: |
| `0.10` | 2,321.31 ms | 2,282.97 ms | **820.58 ms** | **`2.78x`** |
| `0.25` | 6,349.44 ms | 4,954.81 ms | **2,838.07 ms** | **`1.75x`** |

## Artifact Checksums
- `runs_v3/research_round180/results.json`: `5e3d0e7caf1f18c1542dec45938a629ed6082dfe92a4af41c4d5db37e2acd453`
- `runs_v3/research_round180_part2/results.json`: `5e56c877710a2dd4fd9c01619379e9831ffb7f6949699798286fda455482214a`

## Open Items
- Round 180 `#3` (live retrieval under changing auth/blocked winners/migration), `#4` (independent active-relevance protection), `#5` (matched live scaling up to 250k+), `#6` (autonomous query-dependent allocation controller), and `#7` (empirical validation around `L*(rho)`) remain open for follow-up.
- Keep autonomous permanent writes and shared production serving in shadow mode pending independent review of Round 180.
