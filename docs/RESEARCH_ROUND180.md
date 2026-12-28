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
- `runs_v3/research_round180_part3/results.json`: `bbb3a1b45e8d1735e6ddc1fa134e62b09b9bee1340749964e47c396be77e1c1d`
- `runs_v3/research_round180_part4/results.json`: `1e5d9e193c17ac1f0ed8a13638574125869a14941c272556a9df4b010c71e443`
- `runs_v3/research_round180_part5/results.json`: `28ba5e863943405c90c12077c12454b6edc4ad7afd5974d8af6e3e11c5fd17fb`
- `runs_v3/research_round180_part6/results.json`: `d0a36584177740ccf6c32ec00811a72922ca134326ab43ce6755b2d4287c4ecf`
- `runs_v3/research_round180_part7/results.json`: `8d6f685a9a89174e66ac826df008cbffcafbdcda20d51fc4abee2651399879d4`

### 4. Live Dynamic Authorization & Migration (`#3`, `research_round180_part3.py`)
`6` scenarios through `AuthBoundCompactCacheV180.query_dual_channel_authoritative` (clean read, revoked active/dormant winners, short dormant list, all-blocked dormant channel, stale `mv=1` refusal, live migration to `mv=2`):
- **`I = 1.0`**, **`A = 1.0`**, **`R = 1.0`**, **`passed = True`**.

### 5. Causal Query-Adaptive Dormant-Slot Controller (`#6`, `research_round180_part4.py`)
Uses only observable margin `m = best_dor - best_act` (`m < -0.05 -> k_D=1`, `m > 0.05 -> k_D=5`, else `k_D=3`) on `N=100,000`:

| Policy | Mean `k_D` | `H_A` | `H_D` | `nDCG@10` |
| --- | ---: | ---: | ---: | ---: |
| `fixed_10_0` | 0.00 | 276 (0.6419) | 0 (0.0000) | 0.2888 |
| `fixed_8_2` | 2.00 | 266 (0.6186) | 122 (0.4502) | 0.3271 |
| `fixed_7_3` | 3.00 | 259 (0.6023) | 136 (0.5018) | 0.3308 |
| **`fixed_6_4`** | **4.00** | 256 (0.5953) | **148 (0.5461)** | **`0.3349`** |
| `causal_adaptive_margin` | 2.50 | 258 (0.6000) | 125 (0.4613) | 0.3294 |

### 6. Empirical `L*(rho)` Validation & `250k` Semantic Interference (`#7` & `#5`, `research_round180_part5.py`)
- **Empirical crossover matches vs R179 `L*(rho)` predictions:** `rho=0.10`: `2/4`, `rho=0.25`: `3/4`, `rho=0.50`: `2/4` (`7/12` overall — confirms the linear formula is approximate near the boundary and warrants direct persistent-cache comparison).
- **`250,000`-vector semantic interference (`100k` real + `150k` `cos=0.90` perturbed FiQA competitors):**
| Policy | `H_A` (`n=430`) | `H_D` (`n=271`) | `nDCG@10` |
| --- | ---: | ---: | ---: |
| `dual_8_2` | 244 (0.5674) | 107 (0.3948) | 0.2949 |
| `dual_7_3` | 236 (0.5488) | 120 (0.4428) | 0.2968 |
| **`dual_6_4`** | 232 (0.5395) | **131 (0.4834)** | **`0.2975`** |

### 7. `500k` Semantic Interference & Calibrated NFCorpus Margin Controller (`#5` & `#6`, `research_round180_part6.py`)
- **`500,000`-vector semantic interference (`100k` real + `400k` `cos=0.90` perturbed FiQA competitors):**
| Policy | `H_A` (`n=430`) | `H_D` (`n=271`) | `nDCG@10` |
| --- | ---: | ---: | ---: |
| `dual_8_2` | 223 (0.5186) | 93 (0.3432) | 0.2670 |
| **`dual_7_3`** | **218 (0.5070)** | 107 (0.3948) | **`0.2695`** |
| `dual_6_4` | 209 (0.4860) | **117 (0.4317)** | 0.2693 |

- **Calibrated cross-domain margin controller on BEIR NFCorpus (disjoint `50/50` split, calibrated `t_lo=-0.10, t_hi=+0.02`):**
| Policy | Mean `k_D` | `H_A` | `H_D` | `nDCG@10` |
| --- | ---: | ---: | ---: | ---: |
| `fixed_10_0` | 0.00 | 875 (0.6939) | 0 (0.0000) | 0.2878 |
| `fixed_8_2` | 2.00 | 847 (0.6717) | 469 (0.4114) | 0.3041 |
| `fixed_7_3` | 3.00 | 822 (0.6519) | 538 (0.4719) | 0.3056 |
| `fixed_6_4` | 4.00 | 807 (0.6400) | 588 (0.5158) | 0.3056 |
| **`calibrated_margin`** | **3.01** | **824 (0.6534)** | 517 (0.4535) | **`0.3068`** |

### 8. `1,000,000`-Vector Scaling & Zero-Shot SciFact Transfer (`#5` & `#6`, `research_round180_part7.py`)
- **`1,000,000`-vector semantic interference (`100k` real + `900k` `cos=0.90` perturbed FiQA competitors):**
| Policy | `H_A` (`n=430`) | `H_D` (`n=271`) | `nDCG@10` |
| --- | ---: | ---: | ---: |
| `dual_8_2` | 201 (0.4674) | 85 (0.3137) | 0.2458 |
| `dual_7_3` | 196 (0.4558) | 93 (0.3432) | 0.2481 |
| **`dual_6_4`** | 194 (0.4512) | **100 (0.3690)** | **`0.2511`** |

- **Zero-shot transfer of NFCorpus-calibrated margin controller (`t_lo=-0.10, t_hi=+0.02`) to BEIR SciFact (`5,183` docs, `1,109` queries):**
| Policy | Mean `k_D` | `H_A` | `H_D` | `nDCG@10` |
| --- | ---: | ---: | ---: | ---: |
| `fixed_10_0` | 0.00 | 625 (0.8389) | 0 (0.0000) | 0.4536 |
| `fixed_8_2` | 2.00 | 609 (0.8174) | 317 (0.7355) | 0.5283 |
| `fixed_7_3` | 3.00 | 606 (0.8134) | 335 (0.7773) | 0.5355 |
| `fixed_6_4` | 4.00 | 598 (0.8027) | 341 (0.7912) | 0.5392 |
| **`nfcorpus_transfer_margin`** | **2.95** | **604 (0.8107)** | 326 (0.7564) | **`0.5406`** |

## Open Items
- All Round 180 investigations and extensions (`#1`–`#8`, up to `1,000,000` vectors and zero-shot NFCorpus → SciFact transfer) have committed results and verified manifests.
- Keep autonomous permanent writes and shared production serving in shadow mode pending independent review of Round 180.
