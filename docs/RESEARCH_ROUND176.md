# Research Round 176 — Single-Snapshot Atomic `7+3`, Disclosure Counter, Independent Oracle, and Cgroup Memory Reconciliation

**Review baseline:** `4faf456` (`4faf456ba5c6d58c0681edf8fb16f72b02222109`)  
**Parent repo commit:** `14a9f2afb230e0fca9b3205ea56b110a8e29bdae`  
**Unit tests:** `60/60 OK` (`test_manifold_v1`, `test_manifold_v2`)

## Summary of Fixes & Results

### 1. Single-Snapshot Atomic `7+3` Retrieval (`#1`, `research_round176.py`)
`AuthBoundCompactCacheV176.query_dual_channel_atomic` binds **one** immutable snapshot `entry` (`gen`, `auth_rev`, `fact_revs`, `elig_ids`, `X_comp`) and scores **both** active (`k_active=7`) and dormant (`k_dormant=3`) channels from that exact same entry.
- Exact `auth_rev 2 -> 3 -> 4` split-read sequence:
  - `rev 2`: `0` included, `10` excluded.
  - `rev 3`: neither `0` nor `10` included.
  - `rev 4`: `0` excluded, `10` included.
- `never_both_0_and_10 = True`.

### 2. Accurate Disclosure Failure Detection (`#2`, `research_round176.py`)
Maintains an independent `perm_history[(store_id, session_id, auth_rev)]` map and checks every returned ID and revision:
- `clean_violations = 0`
- Forced `77` prohibited IDs injected with plausible revisions: **`injected_detected = 77/77`**.

### 3. Independent Eligible FP32 Ranking Oracle (`#3`, `research_round176.py`)
Computes eligible FP32 rankings directly from raw `Y` outside the cache and validates all five fault controls:
- `clean_ok = True`
- `fault_swap_caught = True`
- `fault_wrong_channel_caught = True`
- `fault_duplicate_caught = True`
- `fault_len9_caught = True`
- `fault_len11_caught = True`

### 4. Cgroup v2 Memory Reconciliation (`#7`, `research_round176_part2.py`)
Recorded inside `systemd-run --user --scope -p MemoryMax=128M -p MemorySwapMax=0`:
| Stage | `VmRSS` | `VmHWM` | `memory.max` | `memory.current` | `memory.peak` | `anon` | `file` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `before_imports` | 18,176 kB | 18,176 kB | 134,217,728 B | 8,224,768 B | — | — | — |
| `after_mmap` | 32,948 kB | 32,948 kB | 134,217,728 B | 16,928,768 B | 16,928,768 B | — | — |
| `after_scoring` | 108,496 kB | 108,496 kB | 134,217,728 B | 17,190,912 B | 17,190,912 B | 16,416,768 B | 0 B |

Reconciles the earlier `ru_maxrss = 1078.97 MB` figure: `VmHWM` after scoring is `108.50 MB` (~73 MiB file-backed mmap pages already cached by the host), while the cgroup v2 `memory.peak` charged inside the `128 MiB` scope is `17.19 MB` (`anon = 16.42 MB`, `file = 0 B`).

## Artifact Checksums
- `runs_v3/research_round176/results.json`: `06600faa389cb5261403d9cfe3baec2adbaa46da1875d38f4fef93482c167e91`
- `runs_v3/research_round176_part2/results.json`: `2783db1c9f286b6593309b087754a81fd80453ec64a4d43bb139822800bf71fc`
- `runs_v3/research_round176_part3/results.json`: `6eb65428f63f6f1b7f321c450ff5ff67628ba9a37b583dab8060efd22ce24038`
- `runs_v3/research_round176_part4/results.json`: `57a163afdcb52b51d759464900d36cacfd347edac1a3002d90b90a415fe50510`
- `runs_v3/research_round176_part5/results.json`: `07913cd3cc278b4bfb179c3fad3ba2c7dd2368bd6554a02b4443ea948e2af9b5`

### 5. Displaced Active Results & Sample Independence (`#5` & `#6`, `research_round176_part3.py`)
- **Cross-round normalized text overlap (`#6`):** `r175_vs_test_dev = 0`, `r175_vs_r173_r174 = 0`, `remaining_disjoint_train_qids = 1,147`.
- **Paired nDCG@10 difference (`7+3 - 8+2`):** `+0.00089`, 95% bootstrap CI `[-0.00356, +0.00515]`.
| Policy (`total_k=10`) | Active Hit@10 | Lost Rel Active Docs | Dormant Hit@10 | Overall nDCG@10 |
| --- | ---: | ---: | ---: | ---: |
| `active_10_0` | 271/428 | 0 | 0/266 | 0.2856 |
| `zero_c0` | 255/428 | 40 | 134/266 | 0.3750 |
| `frozen_cstar` | 271/428 | 0 | 25/266 | 0.3026 |
| `dual_8_2` | 265/428 | 21 | 125/266 | 0.3262 |
| `dual_7_3` | 253/428 | 43 | 137/266 | 0.3271 |

### 6. Statistical Routing Crossover (`#8`, `research_round176_part4.py`)
`30` randomized paired sessions per length `L=1..8` at `10%` eligibility (`2,160/2,160` exact ordered checks):
- `L=1`: `diff=+0.6560 ms`, 95% CI `[+0.3840, +0.8955]` → **`avx512`**
- `L=2`: `diff=+0.0599 ms`, 95% CI `[-0.0668, +0.1969]` → **`inconclusive`**
- `L=3..8`: all strictly negative 95% CIs (`-0.1964` to `-1.1015 ms`) → **`compact_fp32`**

### 7. Full 1,600-Query Live FiQA Replay (`#4`, `research_round176_part5.py`)
Executed all `1,600` real FiQA queries through **`AuthBoundCompactCacheV176.query_dual_channel_atomic`** against a real checkpointed `5,000`-doc FiQA corpus (`store_id="fiqa-live-176"`), with `14` real live revocations across both channels:
- `cache_hits = 1,592`, `cache_rebuilds = 8`, `refusals = 0`
- **`oracle_mismatches = 0/1,600`** (independent eligible FP32 oracle checked every query)
- **`disclosure_violations = 0/1,600`** (independent permission history checked every query)
- **`active_identity_losses = 0/696`**
- **`dormant_hit10 = 637/888 (0.7173)`**
- Latency: `p50 = 11.728 ms`, `p95 = 12.920 ms`, `p99 = 14.146 ms`
- `live_serving_verified = True`

## Open Items
- All eight Round 176 investigations now have committed results and verified manifests.
- Keep autonomous permanent writes and shared cache serving in shadow mode pending independent review of Round 176.
