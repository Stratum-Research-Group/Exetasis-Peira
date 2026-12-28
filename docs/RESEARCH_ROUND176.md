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

## Open Items
- Round 176 `#4` (full 1,600-query live FiQA replay through `query_dual_channel_atomic`), `#5` (displaced active results paired between 8+2 and 7+3), `#6` (cross-round normalized text deduplication), and `#8` (`30+` paired routing sessions per length 1–8) remain open for follow-up.
- Keep autonomous permanent writes and shared cache serving in shadow mode pending independent review of Round 176.
