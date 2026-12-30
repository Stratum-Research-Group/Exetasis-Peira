# Research Round 254

- **Review baseline:** `2844ff1` (independent Windows review of Round 252)
- **Frozen prior worker:** `round241_worker.py` (`sha256=11382e6224622a511c2ad833f9a53d2ab990756673922fde030115f1f96f68cc`) — untouched
- **New versioned worker:** `round254_worker.py` (`sha256=074d0f3c85e33405bd1b3748ee13d52411a5dc5cfcc59753b31990a03b533db9`)

## Phase A — Bounded Monotonic SQLite Transaction Worker (`#6–#7`, `research_round254_phaseA_deadline_worker.py`)

- **Script:** `research_round254_phaseA_deadline_worker.py`
- **Results:** `runs_v3/research_round254_phaseA_deadline_worker/results.json` (`sha256=f7627b3dd688e888e8efec69ce41066f2117a5c33707a99737245e54e7bc7de5`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Implementation:** `bounded_sqlite_tx_v254` and `unified_staged_worker_v254` enforce `timeout=0.0`, `PRAGMA busy_timeout=0`, and a single monotonic remaining-time retry loop (`min(0.002, rem)`) across `BEGIN IMMEDIATE`, statement execution, and `COMMIT` retries, with non-mutating write admission probing on `led.db`, `stg.db`, and `pub.db` before entering `unified_staged_worker_v241`.
- **Linux results (`sqlite=3.55.0`):**
  - 48-trial matrix (`{25, 50, 100, 200} ms × {DELETE, WAL} × {reader, writer} × 3`): **`12` `timely_commit`, `36` `timely_timeout`, `0` `late_commit`, `0` `late_timeout`**.
  - Live `unified_staged_worker_v254`: `clean_commit_ok=True`, `idempotent_replay_ok=True`, `contended_pub_timeout_ok=True` (**`25.06 ms`** against `25.0 ms` budget, `mutated=False`).

## Part 2 — Repeated Post-COMMIT Interruption & Independent Serial-History Fix (`#8–#9`, `research_round254_part2_repeated_postcommit_recovery.py`)

- **New versioned worker:** `round254b_worker.py` (`sha256=b9592f4dcaf07df889031df7eb26b9bb20f3ccf468532ea20e38368df4397b0f`) — leaves both `round241_worker.py` and `round254_worker.py` untouched.
- **Script:** `research_round254_part2_repeated_postcommit_recovery.py`
- **Results:** `runs_v3/research_round254_part2_repeated_postcommit_recovery/results.json` (`MANIFEST.sha256: OK`, `all_ok=true`, `elapsed_s=0.811`)
- **New P0 Defect Reproduced (`v241` / `v254`):**
  - When `p1` crashes via `os._exit(77)` immediately after `pub.db` `COMMIT`, `pending_op_digests_json` still contains `{"p1": ...}` and `publications` has `[1, 2]` with no `p1` receipt.
  - A competing writer `p2` under `v241`/`v254` commits gen 3 **without** recovering `p1`, permanently orphaning `p1`'s receipt (`['p0', 'p2']`) and leaving `pending_state_nonzero`, while subsequent `recover_and_reconcile_v241` reports `ok=True, idempotent_noop=True`.
- **Verified Fix (`round254b_worker.py`):**
  - Adds fail-closed `_check_unrecovered_ops_v254b` checking `pending_op_digests_json` and `publications.idempotency_key` membership in both receipt ledgers before invoking `unified_staged_worker_v241`.
  - Competing writer `p2` fails closed with `reason="pending_recovery_required"`, `pending_other=["p1"]`, `missing_receipts=["p1"]`, `committed=False`, `mutated=False`.
  - Survives **4 consecutive post-`COMMIT` subprocess crashes** (`p1` `pub.db` exit `77`, recovery #1 `stg.db` exit `78`, `p2` `pub.db` exit `80`, recovery #2 `stg.db` exit `81`), converges cleanly, and returns `idempotent_noop=True` on replay.
  - Independent serial-history reconstruction (`_validate_storage_v252`, 100% pre-write derived expectations): **`ok=True, reasons=[]`**; both negative controls (receipt gen `99`, deleted `p2` proposal) rejected.

## Part 3 — Live Concurrent Authorization Queue (`#3`, `research_round254_part3_live_concurrent_auth_queue.py`)

- **Script:** `research_round254_part3_live_concurrent_auth_queue.py`
- **Results:** `runs_v3/research_round254_part3_live_concurrent_auth_queue/results.json` (`MANIFEST.sha256: OK`, `all_ok=true`, `elapsed_s=0.107`)
- **Setup:** Genuine concurrent multi-threaded queue (`queue.Queue`, 1 producer, 2 workers, 1 live auth-churn writer across `40` epochs including sparse `4`-eligible and empty `0`-eligible epochs), recording `enqueue_auth_rev`, `exec_auth_rev`, and `resp_auth_rev` per request.
- **Results:**
  - `1,200/1,200` requests passed `_validate_queue_batch` under the execution-snapshot contract (`26` epochs observed, `113` sparse, `80` empty, `batch_validation_reason="ok"`).
  - Measured live drift: `enqueue_to_exec_drift=724`, `exec_to_resp_drift=32`, `revoked_under_resp_epoch=14`, `revoked_under_final_epoch=1,119` (demonstrating that current-authority-at-emission requires a pre-emission auth fence beyond execution-time snapshotting).
  - **`4/4` negative controls rejected:** duplicate qid (`duplicate_qid_in_batch`), missing qid (`batch_schedule_mismatch`), substituted qid (`invalid_or_unscheduled_qid`), stale `auth_rev` (`auth_rev_schedule_mismatch`).

## Part 4 — FiQA Executable Equal-Cost Mixture Comparison (`#11`, `research_round254_part4_fiqa_equal_cost_mixture.py`)

- **Script:** `research_round254_part4_fiqa_equal_cost_mixture.py`
- **Results:** `runs_v3/research_round254_part4_fiqa_equal_cost_mixture/results.json` (`MANIFEST.sha256: OK`, `all_ok=true`, `elapsed_s=318.963`)
- **Setup:** BEIR `fiqa` (`57,638` docs, `K=256`, `C=50`, `324` cal / `324` held-out eval by SHA-256), randomized interleaved execution on identical indexes with paired `Δ nDCG@10` (`10,000` bootstrap `CI95`) and paired `Δ p50` / `Δ p99` latency (`2,000` bootstrap `CI95`).
- **Results (`adaptive - mixture`):**
  - `minilm_l6` (`mix=(13/14, w=0.5273)`, `drift=+2.92%`): `adaptive=1.162 MB / 96.22% / [0.632, 4.241] ms` vs `mixture=1.129 MB / 95.22% / [0.884, 1.216] ms` | `ΔnDCG=+0.003644 [-0.005657, +0.014329]`, `Δp50=-0.252 ms [-0.286, -0.204]`, **`Δp99=+3.026 ms [+2.067, +4.386]`**.
  - `bge_small` (`mix=(71/72, w=0.6472)`, `drift=-0.53%`): `adaptive=3.810 MB / 99.13% / [6.140, 9.457] ms` vs `mixture=3.830 MB / 98.76% / [5.753, 8.003] ms` | `ΔnDCG=+0.001473 [-0.000212, +0.004630]`, `Δp50=+0.387 ms [+0.275, +0.517]`, **`Δp99=+1.454 ms [+0.285, +4.817]`**.
- **Conclusion:** Both nDCG gains span `0` at matched bytes, while the `p99` tail-latency penalty is statistically significant on both encoders.

## Open Gates
- Independent native Windows verification covering Round 253 (`f52a862..e52f239`) and Round 254 (`round254_worker.py`, `round254b_worker.py`, Part 3 live concurrent auth queue, and Part 4 FiQA equal-cost mixture).
- Autonomous permanent writes and shared production serving remain in **shadow mode**.
