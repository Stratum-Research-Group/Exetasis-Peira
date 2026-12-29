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

## Verification & Open Gates

- **Unit tests:** `OPENBLAS_NUM_THREADS=2 ~/clutch-venv/bin/python -m unittest test_manifold_v1 test_manifold_v2` → `60/60 OK` (`0.551s`).
- **Open gates:**
  - Remaining Round 206 phases (native Windows confirmation of `#1`, `#3`, `#5`, `#6`, and the tie-safe FP64 reference) remain open for independent Round 207 review.
  - Note: `query_with_provenance_v206` now strictly requires an explicit 9th provenance element from any underlying reader; wiring a production 9-tuple SQLite-snapshot reader into the legacy `AuthBoundCompactCacheV199.query_dual_channel_authoritative` method remains an explicit integration step before leaving shadow mode.
  - Autonomous permanent writes and shared production serving remain in **shadow mode**.
