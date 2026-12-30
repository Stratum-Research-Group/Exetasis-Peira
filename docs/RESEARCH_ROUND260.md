# Research Round 260

- **Review baseline:** `0753a84` (independent native Windows review of `f611b8b`)
- **Prior workers (all untouched):**
  - `round241_worker.py` (`sha256=11382e6224622a511c2ad833f9a53d2ab990756673922fde030115f1f96f68cc`)
  - `round257_worker.py` (`sha256=60615ae2c1d6ebf441a1a1fdaf8af9cb051619e28723fdb959772e28cde4095c`)
  - `round258_worker.py` (`sha256=1b70ec106461892b6f7d617c4c61a6153dbe5a048ca980084c7002c85f18287a`)
- **New versioned worker:** `round260_worker.py` (`sha256=938576166e91e3376d31a4498c0671fdc7d4cee488133069a01f37e0a698579c`)

## Phase A — All Worker-Side Findings from Review `0753a84` Fixed (`#1–#6`, `research_round260_phaseA_v260_fixes.py`)

- **Script:** `research_round260_phaseA_v260_fixes.py`
- **Results:** `runs_v3/research_round260_phaseA_v260_fixes/results.json` (`MANIFEST.sha256: OK`, `all_ok=true`, `elapsed_s=0.447`)
- **Verified fixes:**
  1. **Structured `OSError(28)` + immutable pending-operation ownership (`#1–#3`):**
     - `OSError(errno.ENOSPC)` on checkpoint `os.replace` returns structured `reason="storage_exhausted"`, `errno=28`, `mutated=True`, `requires_recovery=True`, `recovery_action=...`.
     - Conflicting retry on `p1` returns structured `reason="immutable_conflict"` and restores the deleted pending digest atomically (`conflict_restored_pending=["p1"]`, `p1_digest_preserved_after_conflict=True`).
     - `_check_unrecovered_ops_v260` checks `pending_op_digests_json`, `proposals.status='pending_apply'`, and missing journal receipts — competing `p2` fails closed with `pending_recovery_required`, `pending_other=["p1"]`.
  2. **SQLite timeout consistency (`#5`):** `bt_direct=0`, `bt_paren=0` (`PRAGMA busy_timeout(654)`), `bt_cursor=0`, `bt_script=0` (`executescript`), ordinary SQL literals preserved verbatim, unrelated callers keep `busy_timeout=3000`.
  3. **Store-lock lifecycle reclamation (`#6`):** refcounted `_STORE_LOCKS` leaves `0` entries after `10,000` distinct store-lock lifetimes (`before=0`, `after_10k_lifetimes=0`).
  4. **Concurrent writer races:** `2/8/32` writers each yield `1` winner, `0/39` false mutated losers, `0/39` false recovery losers.

## Part 2 — Independent Pure-Python Ranking Oracle & Backpressure Controls (`#7–#10`, `research_round260_part2_independent_oracle_backpressure.py`)

- **Script:** `research_round260_part2_independent_oracle_backpressure.py`
- **Results:** `runs_v3/research_round260_part2_independent_oracle_backpressure/results.json` (`MANIFEST.sha256: OK`, `all_ok=true`, `elapsed_s=0.151`)
- **Verified controls against zero-shared-code `_oracle_pure_python_topk`:**
  - `normal_selector`: **`valid=True`**, `1,000` emitted, `0` disclosures, **`0/1,000` mismatches**.
  - `neg_reversed_selector`: **`valid=False`**, **`1,000/1,000` mismatches caught**.
  - `neg_always_empty_selector`: **`valid=False`**, **`1,000/1,000` mismatches caught**.

## Part 3 — Integrated Dual-Store 256-Transition Oracle Lifecycle (`#11`, `research_round260_part3_dual_store_oracle_256.py`)

- **Script:** `research_round260_part3_dual_store_oracle_256.py`
- **Results:** `runs_v3/research_round260_part3_dual_store_oracle_256/results.json` (`MANIFEST.sha256: OK`, `all_ok=true`, `elapsed_s=0.29`)
- **Verified across stores `A` and `B`:** `256` directed transitions each (`512` total), `4,096` requests/store (`8,192` total), `3,840` retries/store, **`100.0%` availability**, **`0` disclosures**, **`0/8,192` pure-Python oracle mismatches**.

## Part 4 — Multi-Seed Online Routing Replication (`#12`, `research_round260_part4_multiseed_online_routing.py`)

- **Script:** `research_round260_part4_multiseed_online_routing.py`
- **Results:** `runs_v3/research_round260_part4_multiseed_online_routing/results.json` (`MANIFEST.sha256: OK`, `all_ok=true`, `elapsed_s=60.1`)
- **Results (`scidocs`, `minilm_l6`, `3` randomized builds, online centroid scoring+ordering timed, `K256 - K128` `Δ p99` `CI95`):**
  - `seed=2601`: `eq_byte=[-0.127, -0.417, +0.124]` | `eq_row=[+0.287, +0.143, +0.408]`.
  - `seed=2602`: `eq_byte=[+0.132, +0.072, +0.236]` | `eq_row=[+0.488, +0.421, +0.622]`.
  - `seed=2603`: `eq_byte=[+0.133, -0.001, +0.294]` | `eq_row=[+0.484, +0.298, +0.603]`.
- **Conclusion:** At **`equal_row`**, `K=256` is robustly slower than `K=128` (`mean Δp99=+0.420 ms`, **`3/3` seeds `CI95 > 0`**). At **`equal_byte`**, Round 259's single-seed `-0.258 ms` `p99` win does **not** replicate (`mean Δp99=+0.046 ms` across 3 seeds).

## Open Gates
- Independent native Windows release verification (`#15`) of `round260_worker.py`, Part 2 (`#7–#10`), and Part 3 (`#11`).
- Autonomous permanent writes and shared production serving remain in **shadow mode**.
