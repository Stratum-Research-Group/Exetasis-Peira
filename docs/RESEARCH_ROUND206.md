# Round 206 Research Results (Review Baseline `c5b2c7d`)

- **Base commit:** `5aedf274373f61a1c54c14a151dc4a242b5fb096`
- **Review baseline:** `c5b2c7d` (Round 205 independently reviewed + 15 Round 206 research directions)
- **Status:** **Shadow mode maintained** for autonomous permanent writes and shared production serving pending independent Round 207 review.
- **Frozen shared worker:** `round206_worker.py` (`sha256=29bc31ba34956eec6a5ece2c3713bd47a12bb5fb3eb3ee240a723a056d0b4672`) — frozen before Phase A execution.

## Acknowledged Native Windows Review `c5b2c7d` Results

- Verified **3/3** Round 205 manifests and identical frozen worker SHA, **60/60** native Windows unit tests, local mutex deadline **`62.4 ms`** (down from `306 ms`), **12/12** Windows lock-contention timeouts, concurrent publication version **`26`** with zero errors, SQLite special-character paths (`#`), and **5/5** simulated crash boundaries recovered.

## Phase A — Priority Engineering Fixes `#1, #3, #5, #6` & Tie-Safe FP64 (`research_round206_phaseA.py`, `0.065s`)

- **Script:** `research_round206_phaseA.py` (`sha256=9299e610b4c587d9b84872e001485d81c3c78d98a56cf49e0e507b8c6a30b08e`)
- **Results:** `runs_v3/research_round206_phaseA/results.json` (`sha256=a8ee0ce6cd37730694851057d33e7ecdccaaa74a88375a3379490b8898d9682d`, `MANIFEST.sha256: OK`, `all_ok=true`)

| Finding (`c5b2c7d`) | Fix in `round206_worker.py` | Verified Phase A Result |
| --- | --- | --- |
| `#1` Actual inner response provenance (8-tuple fallback) | `query_with_provenance_v206` fails closed if `len(res) < 9` or `inner_store_id` is empty/non-str (no fabrication from `db_store_id`) | `eight_tuple_reason="missing_inner_store_provenance"`, `spoof_b_reason="inner_store_provenance_mismatch"`, `good_reason="ok"`, `ok=true` |
| `#3` Publication retry deadline (`162.86 ms` vs `50 ms`) | Single absolute `deadline` passed through local mutex, OS file lock, AND `write_sidecar_atomic_v206` retries | `timed_out=true`, **`elapsed_ms=50.12`** (`timeout_ms=50.0`), `ok=true` |
| `#5` Strict schedule validation | `validate_accounting_v206` enforces strict non-neg int `req_id` (no bool), exact `allowed_phases`, finite `0<=min_transition_avail<=1`, non-empty schedule | `clean_ok=true`, `extra_phase_rej=true`, `bool_id_rej=true`, `nan_floor_rej=true`, `empty_rej=true`, `ok=true` |
| `#6` Checkpoint digest consistency | `_is_valid_meta_schema_v206` enforces `^[0-9a-f]{64}$` and `write_sidecar_v206` verifies actual SHA-256 of `ck_p` on disk (`verify_file_digest=True`) | `non_hex_reason="invalid_meta_schema"`, `wrong_digest_reason="ckpt_digest_mismatch"`, `good_ok=true`, `ok=true` |
| Tie-safe FP64 reference | `argpart_fp64_tiesafe_v206` includes all candidates `>= k`-th score before deterministic `(-score, idx)` sort | `top10=[0..9]`, `ok=true` |

## Phase B — Numerical, Memory, Deadline & `SIGKILL` (`research_round206_phaseB.py`, `1.108s`)

- **Script:** `research_round206_phaseB.py` (`sha256=12248573c5eb6b2864467fb51fa067bdc3f28d1c422c5302b27b56791a084bbb`)
- **Results:** `runs_v3/research_round206_phaseB/results.json` (`sha256=989ece93f71b1e6bf746c054e5902f418f89e0aaa745813d1ab62323cbaa2f4e`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Deadline storm:** `12/12` timed out in **`[50.11, 50.20] ms`** (`50.0 ms` deadline).
- **Concurrent monotonic advance (`8 × 25`, `verify_file_digest=True`):** `final_version=26`, `corrupt=0`, `errors=0`, `retained=0`.
- **5-boundary Linux `SIGKILL` recovery (real 64-hex SHA-256):** `recovered_count="5/5"`, `dup_idempotent=true`.
- **Tie-safe FP64 reference bench (`57,638` docs, `n_queries=30`):** `0` mismatches, `v203_ms=4.174` vs `ts64_ms=20.813` (`4.99×`).

## Phase C — 3-Store Provenance, Serving Economics & 64k Schedule (`research_round206_phaseC.py`, `2.405s`)

- **Script:** `research_round206_phaseC.py` (`sha256=2c53985e813a271e3fc3d8b1b377af0d355f52688fef459f07fef29da34b14ff`)
- **Results:** `runs_v3/research_round206_phaseC/results.json` (`sha256=37eb51435b8b09609092f56864ebb2cacb7a0ed428fe4ae743658066fd27a570`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **3-store fail-closed provenance (`store#A 206/stage#A.sqlite`):** `store-A` → `ok`; 8-tuple → `missing_inner_store_provenance`; `store-B` / `store-C` → `inner_store_provenance_mismatch`.
- **Dual-channel tie-safe economics (`n_queries=30`):** `57,638` docs: `0` mismatches, `4.414` vs `21.477 ms` (`4.87×`); `100,000` docs: `0` mismatches, `7.735` vs `35.675 ms` (`4.61×`).
- **64,000-request strict schedule + 6 negative controls:** `stable_gen1` (`30,000/30,000`), `transition_1_to_2` (`3,900/4,000`, `100` refused), `stable_gen2` (`30,000/30,000`), `ok=true`.

## Part 4 — 9-Tuple SQLite-Snapshot Reader (`research_round206_part4.py`, `0.015s`)

- **Script:** `research_round206_part4.py` (`sha256=0a275aab2c5768f0f88f56184e815afd93af5d6dbbc00f87bb107e11022fa2a9`)
- **Results:** `runs_v3/research_round206_part4/results.json` (`sha256=6fea4f2d47aef0e9fd1f16ff6147df4f4d8ed2b5bb1d644ab34e770e6709aa5b`, `MANIFEST.sha256: OK`, `all_ok=true`)
- Three genuine populated SQLite stores (`store#A`, `store#B`, `store#C`), reading `store_id`, `auth_rev`, and `winner` inside ONE `BEGIN`/`COMMIT` read-only SQLite snapshot:
  - `store-A` legitimate → `reason="ok"`, `comb=[2]`, `inner_store_id="store-A"`.
  - `store-B` substituted into `store-A` → `reason="inner_store_provenance_mismatch"`, `comb=[]`.
  - `store-C` substituted into `store-A` → `reason="inner_store_provenance_mismatch"`, `comb=[]`.
  - Legacy 8-tuple reader → `reason="missing_inner_store_provenance"`, `comb=[]`.

## Verification & Open Gates

- **Shared worker consistency:** All **4** Round 206 manifests (`phaseA`, `phaseB`, `phaseC`, `part4`) report exact `worker_sha256=29bc31ba34956eec6a5ece2c3713bd47a12bb5fb3eb3ee240a723a056d0b4672`.
- **Unit tests:** `OPENBLAS_NUM_THREADS=2 ~/clutch-venv/bin/python -m unittest test_manifold_v1 test_manifold_v2` → `60/60 OK` (`0.550s`).
- **Open gates:**
  - Native Windows confirmation of `#1`, `#3`, `#5`, `#6`, the tie-safe FP64 reference, and the 9-tuple SQLite-snapshot reader remains open for independent Round 207 review.
  - Note: wiring the 9-tuple SQLite-snapshot reader directly into the legacy `AuthBoundCompactCacheV199.query_dual_channel_authoritative` method remains an explicit integration step before leaving shadow mode.
  - Autonomous permanent writes and shared production serving remain in **shadow mode**.
