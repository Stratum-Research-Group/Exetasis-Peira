# Round 207 Research Results (Review Baseline `e653920`)

- **Base commit:** `d8629f095c0d67b98fbfc404ec8f9d3d34ec38d7`
- **Review baseline:** `e653920` (Round 206 independently reviewed + 15 Round 207 research directions)
- **Status:** **Shadow mode maintained** for autonomous permanent writes and shared production serving pending independent Round 208 review.
- **Frozen shared worker:** `round207_worker.py` (`sha256=cf111cf30e462fe57611b7d269bcb52824ecfd5471da83566f4e5ed924ba4dca`) — frozen before Phase A execution.

## Acknowledged Native Windows Review `e653920` Results

- Confirmed **4/4** Round 206 manifests and identical frozen worker SHA, **60/60** native Windows unit tests, **12/12** Windows lock-contention timeouts, real Windows sharing violation bounded to **`49.15 ms`** with unchanged metadata, concurrent publication version **`26`** with zero errors, resolved schedule validation regressions, **`100/100`** FP64 ranking reference match, incorrect static checkpoint digest rejected, and cross-store substitution rejected.

## Phase A — Both Critical Findings Resolved (`research_round207_phaseA.py`, `0.177s`)

- **Script:** `research_round207_phaseA.py` (`sha256=97f91635176661539b9aeec151da250e90661747a804d27466b28a6130e17e37`)
- **Results:** `runs_v3/research_round207_phaseA/results.json` (`sha256=d8b7c3a8de2e6596daa9e02b2ae0168e3de3579801e5f8d15c7be787cb906277`, `MANIFEST.sha256: OK`, `all_ok=true`)

| Critical Finding (`e653920`) | Fix in `round207_worker.py` | Verified Phase A Result |
| --- | --- | --- |
| Legitimate default cache reads refused (`0/4` served) | `AuthBoundCompactCacheV207` overrides `query_dual_channel_authoritative` to return an explicit 9-tuple ending in SQLite `store_id` (URI-safe RO read) | **`served_ok="4/4"`** (`reason=null`, `oracle_passed=true` on all 4 stores); spoofed `store-1` → `inner_store_provenance_mismatch`; legacy 8-tuple → `missing_inner_store_provenance` |
| Concurrent checkpoint digest TOCTOU race | `write_sidecar_v207` moves `ck_path.exists()` and `_file_sha256(ck_path)` verification **strictly inside** `cross_process_and_local_lock_deadline_v206` | Waiting writer carrying stale v1 digest rejected with `ckpt_digest_mismatch` (`mutated=false`), leaving v2 intact (`final_version=2`) |
| Bounded retry deadline regression check | Shared absolute `deadline` across lock acquisition + `write_sidecar_atomic_v206` retries | `timed_out=true`, `elapsed_ms=50.2` (`timeout_ms=50.0`) |

## Phase B — LIVE 64k Default 9-Tuple Serving, In-Lock SHA-256 & `SIGKILL` (`research_round207_phaseB.py`, `45.788s`)

- **Script:** `research_round207_phaseB.py` (`sha256=f8e40f494d070b5dcad60a77b54fa3395edc3be1a7e9c65aa068461fb0198773`)
- **Results:** `runs_v3/research_round207_phaseB/results.json` (`sha256=de76174af477805c41fe08853c8985edf0d2bab60cea5b9393f4fd8cb2df8276`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **LIVE 64,000-request default 9-tuple serving (`store-A` + `store-B`, NO `inner_fn` override):** `served=64000`, `errors=0`, `ok=true`.
- **Concurrent monotonic advance (`8 × 25`, in-lock SHA-256 check):** `final_version=26`, `corrupt=0`, `errors=0`, `retained=0`, `ok=true`.
- **5-boundary Linux `SIGKILL` recovery (in-lock SHA-256 check):** `recovered_count="5/5"`, `dup_idempotent=true`, `ok=true`.

## Phase C — Tie-Safe Dual-Channel Economics (`research_round207_phaseC.py`, `2.066s`)

- **Script:** `research_round207_phaseC.py` (`sha256=aa3c789c47c16fa7e2d9ee27633b236cdba3eae56f092a63fce57a02ab8c8758`)
- **Results:** `runs_v3/research_round207_phaseC/results.json` (`sha256=419067584d1b7aa3d6b7da9f3242c9fb37ec6a5427532079a4790556687bb620`, `MANIFEST.sha256: OK`, `all_ok=true`)
- `57,638` docs (`n_queries=30`): `0` mismatches, `3.990` vs `20.370 ms` (`5.10×`).
- `100,000` docs (`n_queries=30`): `0` mismatches, `7.206` vs `33.791 ms` (`4.69×`).

## Verification & Open Gates

- **Shared worker consistency:** All **3** Round 207 manifests (`phaseA`, `phaseB`, `phaseC`) report exact `worker_sha256=cf111cf30e462fe57611b7d269bcb52824ecfd5471da83566f4e5ed924ba4dca`.
- **Unit tests:** `OPENBLAS_NUM_THREADS=2 ~/clutch-venv/bin/python -m unittest test_manifold_v1 test_manifold_v2` → `60/60 OK` (`0.578s`).
- **Open gates:**
  - Native Windows confirmation of default `4/4` legitimate reads and the concurrent checkpoint digest race fix remains open for independent Round 208 review.
  - Autonomous permanent writes and shared production serving remain in **shadow mode**.
