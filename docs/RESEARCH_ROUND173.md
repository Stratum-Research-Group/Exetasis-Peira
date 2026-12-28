# Research Round 173 — Cache Isolation, Destination Lineage, Real Fault Boundaries, and Dual-Channel Dormant Retrieval

**Review baseline:** `f9a43ec` (`f9a43ec742a7529303904311098b4f05add1a033`)  
**Parent repo commit:** `d839b60025fe804434e8a7767dad94e62a583a65`  
**Unit tests:** `60/60 OK` (`test_manifold_v1`, `test_manifold_v2`)

## Summary of Fixes & Results

### 1. Cross-Session & Cross-Store Cache Isolation (`#1`, `research_round173.py`)
`AuthBoundCompactCacheV173` in `round173_worker.py` keys every entry strictly by `(store_id, session_id, ckpt_version, auth_rev)` where `store_id` binds `store_meta.store_id` plus resolved `(ck_p, stg_p)` paths. Cached arrays are immutable (`writeable=False`).
- `S -> B -> S` replay (`round172_check.py`): **PASSED** (`s_shared=[1]` matches fresh read, `b_allow=[0]`).
- Inverse `B -> S -> B` replay: **PASSED**.
- Cross-store equal-counter (`storeA` allows `0`, `storeB` revokes `0`, equal `gen` and `auth_rev`): **PASSED**.
- Immutability check: **PASSED**.

### 2. Strict Destination Lineage Enforcement (`#2`, `research_round173.py`)
`export_journal_to_outbox_v173` runs inside one `BEGIN IMMEDIATE` transaction and requires either an empty destination or an exact ordered prefix match against existing `outbox` rows plus strict `+1` revision progression against `kv_state`.
- Exact `3 -> 2` rollback fixture (`other1..other3` drained on fact `0`, incoming `op1..op2`): **REFUSED**, zero rows modified.
- Equal-length divergent history (`foreign1..foreign2` vs `op1..op2`): **REFUSED**, zero rows modified.
- Existing `op2` conflict: **REFUSED**, zero rows modified.
- Valid interrupted prefix (`op1` present, exporting `op1..op2`): **ACCEPTED** (`enqueued=1, skipped_existing=1, drained=1`).
- Exact retry idempotency: **ACCEPTED** (`enqueued=0, skipped_existing=2, drained=0`).

### 3. Concurrent Handoffs (`#3`, `research_round173.py`)
450 barrier-controlled concurrent schedules across two sessions (`S`, `B`), revocation, periodic checkpoint bumps, and stale replica failover (`min_auth_rev`):
- `post_revoke_disclosures`: **0**
- `mixed_gen`: **0**
- `stale_replica_refused`: **True** (`stale_auth_rev`)

### 4. Real Drain Fault Boundaries & Exporter Race (`#4`, `research_round173.py`)
`drain_outbox_with_hooks_v173` executes real subprocess failures at `before_commit`, `after_commit`, and `ack` on batch `3` of `5`:
- All three produced nonzero exit codes with worker/batch attribution and recovered cleanly with zero duplicates (`[1, 2, 3, 4, 5]`).
- `before_commit`: first incomplete prefix `3` (rolled back).
- `after_commit` / `ack`: first incomplete prefix `4` (batch `3` durably committed).
- Parent-deadline worker stall: caught via `subprocess.TimeoutExpired`.
- Two-exporter race + double restart: exact serial parity (`[1, 2, 3, 4]`), zero duplicate effects.

### 5. Real BEIR FiQA Dual-Channel Dormant Retrieval (`#7` & `#8`, `research_round173_part2.py`)
On the exact same 100k docs / 1k human-written FiQA queries (`Q[0:500]` calibration, `Q[500:1000]` held-out, `n_act=137`, `n_dor=266`, `n_any=500`, frozen `c*=0.170029`):

| Policy (`total_k=10`) | Active ID Loss | Active Rel Loss | Dormant Channel Hit@1 | Overall Dormant Hit@10 | Overall nDCG@10 | 1% Bound Proven |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `active_only_10_0` | 0/137 | 0/137 | 0/266 | 0/266 (0.0000) | 0.2856 | `False` |
| `zero_penalty_c_0` | 26/137 | 16/137 | 61/266 | 134/266 (0.5038) | 0.3750 | `False` |
| `calibrated_min_feasible` | 0/137 | 0/137 | 4/266 | 25/266 (0.0940) | 0.3026 | `False` |
| `dual_channel_9_1` | 0/137 | 0/137 | 102/266 | 102/266 (0.3835) | 0.3198 | `False` |
| `dual_channel_8_2` | 0/137 | 0/137 | 102/266 | 125/266 (0.4699) | 0.3262 | `False` |
| `dual_channel_7_3` | 0/137 | 0/137 | 102/266 | 137/266 (0.5150) | 0.3271 | `False` |

`dual_channel_7_3` preserves the primary active answer with **0/137** identity and relevance loss while beating even `zero_penalty_c_0` on dormant Hit@10 (`137/266` vs `134/266`). `stat_1pct_bound_proven` is explicitly separated from `execution_ok` and remains `False` because `n_act=137 < 299`.

## Artifact Checksums
- `runs_v3/research_round173/results.json`: `cc2c27a0bc02e4e11f634b5040da373fb2278e4b4823ce80ecfdf966735122c7`
- `runs_v3/research_round173_part2/results.json`: `a81a82c4e57b8613cc8ea12bf1283b8c01cc4fc300615797149fd0697a474f09`

## Open Items
- Round 173 `#5` (indexed vs unindexed 10k/100k scaling with restarts every 100 ops), `#6` (mask-lifetime 1–16 sweep with forced mismatch control), and `#8` (fresh sample with `n >= 299` baseline-correct queries) remain open for follow-up.
- Keep autonomous permanent writes in shadow mode pending independent review of Round 173.
