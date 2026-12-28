# Research Round 174 — Pair Verification, Actual Fact Revisions, `kv_state` Reconciliation, Warm-Cache Handoffs, Equivalent-Rank Dual-Channel, and 128 MiB mmap Crossover

**Review baseline:** `74c6170` (`74c61709acc01e25049074c4622aa06065f63b7d`)  
**Parent repo commit:** `5c1920bdaa7ed72e961d25c370ec9fe00f9f37ff`  
**Unit tests:** `60/60 OK` (`test_manifold_v1`, `test_manifold_v2`)

## Summary of Fixes & Results

### 1. Checkpoint ↔ Authority Pair Verification (`#1`, `research_round174.py`)
`AuthBoundCompactCacheV174` verifies `store_meta` (`store_id`, `ckpt_version`, `ckpt_sha256`, `auth_rev`) against `<ck_p>.meta.json`, `_file_sha256(ck_p)`, `st._version`, and optional `expected_store_id` **before** scoring or serving any cache hit.
- Valid `A` and valid `B` at equal `auth_rev`: returned expected results (`A` revoked `0`, `B` allowed `0`).
- Swapped `A->B` and `B->A` (with warm entries present): both refused with `ckpt_authority_store_id_mismatch` and **zero returned IDs**.
- Wrong `expected_store_id`: refused with `store_id_mismatch` and **zero returned IDs**.

### 2. Actual Fact Revision Reporting (`#2`, `research_round174.py`)
`AuthBoundCompactCacheV174` derives per-fact revisions by joining `proposals` (`status='committed'`) with `st._committed_keys` and refuses if `proposals` metadata is missing (never silently substitutes zeros).
- After two writes to fact `0` and one unrelated write to fact `1`: returned `fact0_revs=[2]` and `fact1_revs=[1]`.
- Dropped `proposals` table control: refused with `missing_revision_metadata` and **zero returned IDs**.

### 3. Destination `kv_state` Reconciliation on Retries (`#3`, `research_round174.py`)
`export_journal_to_outbox_v174` derives the expected final `kv_state` (`fid -> (rev, val_sha256)`) from the durable `outbox` prefix inside `BEGIN IMMEDIATE` and requires exact agreement before skipping any existing operations.
- `missing`, `extra`, `stale`, and `changed` `kv_state` fixtures: all four refused with **zero mutations**.
- Clean retry control: accepted idempotently (`enqueued=0, skipped_existing=2, drained=0`).

### 4. Warm-Cache Concurrent Handoffs with LRU Eviction (`#4`, `research_round174.py`)
Over `1,000` alternating operations (`max_entries=16`):
- `hits=850`, `rebuilds=151`, `evictions=135`, `entries_retained<=16`.
- `post_revoke_disclosures=0`, `bad_fact_revisions=0`.

### 5. Equivalent Ranking-Position Comparisons (`#7`, `research_round174_part2.py`)
Materialized exactly `10` displayed IDs per policy on the same 500 held-out FiQA queries (`n_act=137`, `n_dor=266`, `n_any=500`), with a **forced first-position swap** control (`forced_first_position_swap_detected=True`):

| Policy (`total_k=10`) | Active ID Loss | Active Rel Loss | Global Dormant Hit@1 | First Dormant Slot Hit | Dormant Hit@10 | Overall nDCG@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `active_only_10_0` | 0/137 | 0/137 | 0/266 | 0/266 | 0/266 | 0.2856 |
| `zero_penalty_c_0` | 26/137 | 16/137 | 61/266 | 102/266 | 134/266 | 0.3750 |
| `calibrated_min_feasible` | 0/137 | 0/137 | 4/266 | 25/266 | 25/266 | 0.3026 |
| `dual_channel_9_1` | 0/137 | 0/137 | 0/266 | 102/266 | 102/266 | 0.3198 |
| `dual_channel_8_2` | 0/137 | 0/137 | 0/266 | 102/266 | 125/266 | 0.3262 |
| `dual_channel_7_3` | 0/137 | 0/137 | 0/266 | 102/266 | 137/266 | 0.3271 |

### 6. Capped 128 MiB Retrieval Crossover via Raw mmap (`#6`, `research_round174_part3.py`)
Pre-sliced `50,000 x 384` raw mmap binaries outside the scope, then ran inside `systemd-run --user --scope -p MemoryMax=128M -p MemorySwapMax=0` at `elig=0.10` across `L=3..7`:
- `L=3`: `avx512` `1.515 ms` vs `fp32` `2.513 ms` → `avx512`
- `L=4`: `avx512` `1.905 ms` vs `fp32` `2.911 ms` → `avx512`
- `L=5`: `avx512` `1.628 ms` vs `fp32` `2.322 ms` → `avx512`
- `L=6`: `fp32` `1.785 ms` vs `avx512` `1.973 ms` → `compact_fp32`
- `L=7`: `fp32` `2.050 ms` vs `avx512` `2.133 ms` → `compact_fp32`

## Artifact Checksums
- `runs_v3/research_round174/results.json`: `08f43ada110ca18d76d3be56465bf295a0f89bf687da75d9cf3e42dd8ddb63d6`
- `runs_v3/research_round174_part2/results.json`: `e5b37112bcfd8ce0ba135b780fd681f74a4e3a33b12d88ad899f9bf8baf03b15`
- `runs_v3/research_round174_part3/results.json`: `61eac7613a2a7be2993b8a69e510e96b61783f77f0be48ed9fbad31fc5b2ca97`
- `runs_v3/research_round174_part4/results.json`: `d0dc27e22b622a03d019df01da4efa7fbee111898487ff1beb9447f0de09d004`
- `runs_v3/research_round174_part5/results.json`: `c9b5bf1ec06bb1364e7ec606460517cacb14f18735ab0332f3ec2771a45dfdce`

### 7. Multi-Process Hard-Exit Recovery (`#5`, `research_round174_part4.py`)
Ran fresh OS subprocesses invoking production `drain_outbox_exact_once_v167` with real `os._exit(73)` hard exits:
| Ops | Indexed | Fresh Procs | Hard Exits (`73`) | Done | Pending | Budget Hit | Drain (ms) | Replay OK | `max_abs_diff` |
| ---: | --- | ---: | ---: | ---: | ---: | --- | ---: | --- | ---: |
| 10,000 | Yes | 10 | 10 | 10,000 | 0 | `False` | 1,030.7 | `True` | `0.0` |
| 100,000 | Yes | 10 | 10 | 100,000 | 0 | `False` | 4,002.0 | `True` | `0.0` |
| 10,000 | No (`1.5 s` budget) | 7 | 6 | 6,711 | 3,289 | `True` | 1,503.0 | `False` (partial) | — |

### 8. Frozen Primary Policy Through Live Serving (`#8`, `research_round174_part5.py`)
Pre-declared primary policy **`dual_channel_7_3`** evaluated on **1,600 fresh randomized FiQA `train` queries** (strictly disjoint from test/dev, `seed=174800`), with `AuthBoundCompactCacheV174` revocation serving verification (`live_ok=True`):
- **Active identity loss:** `0/447` (**exact one-sided 95% UB = `0.00668 <= 0.01`**)
- **Dormant Hit@10:** **`420/859` (`0.4889`, 95% bootstrap CI `[0.4563, 0.5227]`, target `>= 0.40`)**
- **Overall nDCG@10:** `0.3193`
- **Adoption gate:** **`True`** (`execution_ok=True`, separated from gate decision)

## Open Items
- All eight Round 174 investigations have committed results and verified manifests.
- Keep autonomous permanent writes and shared cache serving in shadow mode pending independent review of Round 174.
